import hashlib
import io

import numpy as np
import pytest

from recoverlab import disect


def test_force_reader_preserves_signs_and_requires_aligned_axes(tmp_path):
    path = tmp_path / "force.csv"
    header = "LS-DYNA\nTime,Ma 1 X-force,Time,Ma 1 Y-force,Time,Ma 1 Z-force,\n"
    path.write_text(header + "0,1,0,-2,0,3,\n0.1,4,0.1,-5,0.1,6,\n")
    times, forces = disect.load_forces(path)
    np.testing.assert_array_equal(times, [0, 0.1])
    np.testing.assert_array_equal(forces, [[1, -2, 3], [4, -5, 6]])
    path.write_text(header + "0,1,0,-2,0,3,\n0.1,4,0.2,-5,0.1,6,\n")
    with pytest.raises(ValueError, match="different sample times"):
        disect.load_forces(path)
    path.write_text("Git LFS pointer\n")
    with pytest.raises(ValueError, match="schema"):
        disect.load_forces(path)


def test_motion_reader_checks_duplicated_clocks_and_never_loads_pickle(tmp_path):
    path = tmp_path / "motion.npz"
    positions = np.arange(18).reshape(3, 2, 3)
    times = np.array([[0, 0], [0.1, 0.1], [0.2, 0.2]])
    np.savez(path, times=times, node_positions=positions, indices=[4, 8])
    clock, nodes, indices = disect.load_motion(path)
    np.testing.assert_array_equal(clock, times[:, 0])
    np.testing.assert_array_equal(nodes, positions)
    np.testing.assert_array_equal(indices, [4, 8])
    times[1, 1] = 0.15
    np.savez(path, times=times, node_positions=positions, indices=[4, 8])
    with pytest.raises(ValueError, match="different sample times"):
        disect.load_motion(path)
    np.savez(
        path, times=np.array([object()], dtype=object), node_positions=positions, indices=[4, 8]
    )
    with pytest.raises(ValueError, match="allow_pickle=False"):
        disect.load_motion(path)


def test_reference_download_checks_hashes_and_rejects_corrupt_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(disect, "PROFILES", [("test", "cylinder", "cucumber", 50)])
    content = b"published reference bytes"
    digest = hashlib.sha256(content).hexdigest()
    pointer = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(content)}\n"
    ).encode()

    def response(url, timeout):
        if url.endswith("README.md"):
            return io.BytesIO(b"CC BY-NC 4.0")
        return io.BytesIO(content if "media.githubusercontent.com" in url else pointer)

    monkeypatch.setattr(disect.urllib.request, "urlopen", response)
    manifest = disect.fetch_reference(tmp_path)
    assert len(manifest["files"]) == 2
    assert all(row["sha256"] == digest for row in manifest["files"])
    (tmp_path / "test_resultant_force_xyz.csv").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Cached reference checksum mismatch"):
        disect.fetch_reference(tmp_path)
