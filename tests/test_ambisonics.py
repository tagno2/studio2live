import numpy as np

from arena360.ambisonics import fib_sphere, sh


def test_sn3d_known_values():
    # 정면(az=0, el=0): W=1, Y(ACN1)=sin(az)=0, Z(ACN2)=0, X(ACN3)=1
    y = sh(1, 0.0, 0.0)[0]
    assert np.allclose(y, [1, 0, 0, 1])
    # 왼쪽(az=+90°): Y=1
    y = sh(1, np.pi / 2, 0.0)[0]
    assert np.allclose(y, [1, 1, 0, 0], atol=1e-12)
    # 위(el=+90°): Z=1
    y = sh(1, 0.0, np.pi / 2)[0]
    assert np.allclose(y, [1, 0, 1, 0], atol=1e-12)


def test_sn3d_orthogonality():
    # SN3D: 구면 평균 ∫Y_i Y_j = δ_ij / (2n+1)
    az, el = fib_sphere(4000)
    Y = sh(3, az, el)
    G = Y.T @ Y / len(az)
    n = np.floor(np.sqrt(np.arange(16)))
    assert np.allclose(G, np.diag(1 / (2 * n + 1)), atol=5e-3)
