import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pocket_ec.__main__ import load_model, predict, prepare, rank
from pocket_ec.attention import describe, level_weights
from pocket_ec.decoder import ARCHITECTURES
from pocket_ec.prepare import extract

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pocket.npz"
ROOT = EXAMPLE.parents[1]


class PocketTests(unittest.TestCase):
    def test_scale_manifest(self):
        manifest = json.loads((ROOT / "models.json").read_text())
        sums = dict(
            line.split()[::-1]
            for line in (ROOT / "SHA256SUMS").read_text().splitlines()
        )
        for scale, (pocket, decoder) in ARCHITECTURES.items():
            with self.subTest(scale=scale):
                suffix = "" if scale == "250m-100m" else "-" + scale
                self.assertEqual(decoder.layers, 8)
                self.assertEqual(decoder.width, 64 * decoder.heads)
                self.assertEqual(pocket.width, 64 * pocket.heads)
                for cohort in ("train30", "train100", "hit-ec-pocket"):
                    name = cohort + suffix
                    row = manifest[name]
                    self.assertEqual(row["scale"], scale)
                    self.assertEqual(row["paths"], manifest[cohort]["paths"])
                    self.assertEqual(row["sha256"], sums[name + ".pt"])

    def test_scale_residue_vocabulary(self):
        with np.load(EXAMPLE, allow_pickle=False) as archive:
            from pocket_ec.graph import convert

            graph = convert(dict(archive))
        graph["aa"][0] = 20
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unknown.npz"
            np.savez(path, **graph)
            for cohort in ("train30-50m-50m", "train100-100m-100m"):
                with self.assertRaises(ValueError):
                    prepare(path, cohort)
            self.assertEqual(
                prepare(path, "hit-ec-pocket-50m-100m")["aa"][0].item(), 20
            )

    @unittest.skipUnless(os.getenv("PYTHIA_DIR"), "set PYTHIA_DIR to pythia-pocket")
    def test_pythia(self):
        from pocket_ec.pythia import load_detector

        folder = Path(os.environ["PYTHIA_DIR"])
        source = folder / "aes72_af3.pdb"
        graph = extract(source, "A", detector=load_detector(folder))
        self.assertEqual(len(graph["aa"]), 36)
        self.assertTrue(np.all(graph["pythia_probability"] >= 0.60))
        self.assertEqual(graph["author_residue_id"][0], "77")
        manual = extract(source, "A", set(graph["author_residue_id"]))
        for name, data in manual.items():
            np.testing.assert_array_equal(graph[name], data)

    def test_attention_queries_mask_and_pooling(self):
        # Distinct queries exercise prefix ordering. The third key is padding.
        valid = torch.tensor([[True, True, False]])
        q = torch.arange(5.0).view(1, 1, 5, 1).expand(1, 2, 5, 1)
        k = torch.tensor([0.0, 1.0, 100.0]).view(1, 1, 3, 1).expand(1, 2, 3, 1)
        indices = [0, 3, 1, 4]
        weights = level_weights([(q, k), (q * 0, k)], indices, valid)
        self.assertEqual(weights.shape, (4, 2))
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-6)
        np.testing.assert_allclose(
            weights[:, 1], (torch.tensor(indices).float().sigmoid().numpy() + 0.5) / 2
        )
        self.assertEqual([r["rank"] for r in describe([{}, {}], weights)], [2, 1])

    def test_atom_identifiers(self):
        rows = prepare(EXAMPLE, "train30", attention=True)["residues"]
        self.assertEqual(rows[0]["node_index"], 0)
        self.assertEqual(rows[0]["position"], 104)
        self.assertEqual(rows[0]["author_residue_id"], "104")
        self.assertEqual(rows[0]["aa"], "L")

    def test_ranking(self):
        p = np.array([0.25, 0.375, 0.375])
        self.assertEqual(rank(p, 0.375)[1], [1, 2])
        self.assertEqual(rank(p, 0.4)[1], [1])

    def test_features(self):
        for key in ("train30", "expanded"):
            g = prepare(EXAMPLE, key)
            self.assertEqual(g["node_geom"].shape, (len(g["aa"]), 64))
            self.assertEqual(g["edge_geom"].shape, (g["edge_index"].shape[1], 107))

    def test_structure(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "input.pdb"
            with source.open("w") as stream:
                for i in range(11):
                    for j, name in enumerate(("N", "CA", "C", "O")):
                        x, y, z = 3.6 * i + j, float(j == 1), 0.0
                        suffix = "A" if i == 1 else " "
                        stream.write(
                            f"ATOM  {4 * i + j + 1:5} {(' ' + name):4} GLY A{i + 1:4}{suffix}   "
                            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 10.00          {name[0]:>2}\n"
                        )
                stream.write("END\n")
            ids = {str(i) for i in range(1, 12)}
            ids.remove("2")
            ids.add("2A")
            graph = extract(source, "A", ids)
            self.assertTrue(np.all(graph["cb_source"] == 2))
            with self.assertRaises(ValueError):
                extract(source, "A", ids | {"99"})
            path = Path(folder) / "graph.npz"
            np.savez(path, **graph)
            self.assertEqual(len(prepare(path, "train100")["aa"]), 11)
            second = prepare(path, "train100", attention=True)["residues"][1]
            self.assertEqual(second["chain"], "A")
            self.assertEqual(second["author_residue_id"], "2A")
            self.assertNotIn("position", second)
            del graph["author_residue_id"], graph["chain"]
            np.savez(path, **graph)
            second = prepare(path, "train100", attention=True)["residues"][1]
            self.assertEqual(second, {"node_index": 1, "aa": "G"})

    @unittest.skipUnless(
        os.getenv("POCKET_EC_WEIGHTS"), "set POCKET_EC_WEIGHTS to a model file"
    )
    def test_model(self):
        device = torch.device("cpu")
        bundle = load_model(Path(os.environ["POCKET_EC_WEIGHTS"]), device)
        model, paths, key, threshold = bundle
        meta = json.loads((ROOT / "models.json").read_text())[key]
        self.assertEqual(model.scale, meta["scale"])
        self.assertEqual(sum(p.numel() for p in model.parameters()), meta["parameters"])
        self.assertEqual(len(paths), meta["paths"])
        self.assertEqual(threshold, meta["threshold"])
        result = predict(bundle, EXAMPLE, device, full=True)
        detailed = predict(bundle, EXAMPLE, device, full=True, attention=True)
        attention = detailed.pop("attention")
        self.assertEqual(result, detailed)
        self.assertEqual(attention["ec"], result["top1"])
        rows = attention["residues"]
        self.assertEqual(len(rows), 17)
        for key in ("L1", "L2", "L3", "L4", "mean"):
            self.assertAlmostEqual(sum(r[key] for r in rows), 1, places=5)
        self.assertEqual(sorted(row["rank"] for row in rows), list(range(1, 18)))
        self.assertEqual(predict(bundle, EXAMPLE, device, full=True), result)
        self.assertEqual(result["top1"], "3.2.1.21")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)
        self.assertAlmostEqual(
            np.prod(result["conditionals"]), result["top10"][0]["probability"], places=5
        )


if __name__ == "__main__":
    unittest.main()
