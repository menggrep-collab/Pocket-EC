import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pocket_ec.__main__ import load_model, predict, prepare, rank
from pocket_ec.prepare import extract

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pocket.npz"


class PocketTests(unittest.TestCase):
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
                        stream.write(
                            f"ATOM  {4 * i + j + 1:5} {(' ' + name):4} GLY A{i + 1:4}    "
                            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 10.00          {name[0]:>2}\n"
                        )
                stream.write("END\n")
            ids = {str(i) for i in range(1, 12)}
            graph = extract(source, "A", ids)
            self.assertTrue(np.all(graph["cb_source"] == 2))
            with self.assertRaises(ValueError):
                extract(source, "A", ids | {"99"})
            path = Path(folder) / "graph.npz"
            np.savez(path, **graph)
            self.assertEqual(len(prepare(path, "train100")["aa"]), 11)

    @unittest.skipUnless(
        os.getenv("POCKET_EC_WEIGHTS"), "set POCKET_EC_WEIGHTS to a model file"
    )
    def test_model(self):
        device = torch.device("cpu")
        bundle = load_model(Path(os.environ["POCKET_EC_WEIGHTS"]), device)
        result = predict(bundle, EXAMPLE, device, full=True)
        self.assertEqual(result["top1"], "3.2.1.21")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)
        self.assertAlmostEqual(
            np.prod(result["conditionals"]), result["top10"][0]["probability"], places=5
        )


if __name__ == "__main__":
    unittest.main()
