# Propagation methods (P8)

The package propagates with the **band-limited angular spectrum method** (`reconstruction/numericalPropagation.py`,
offline and realtime; exact within scalar diffraction theory). For comparison and teaching,
`reconstruction/fresnel.py` adds the **Fresnel transfer function** (paraxial approximation of the same transfer
function, same grid as the input).

| Case (λ = 674.994 nm, pitch 0.2 µm, 256 × 256, z = 20 µm) | ASM vs. exact | Fresnel vs. exact |
|---|---|---|
| tilted plane wave, sin θ = 0.05 | < 1e-9 | < 1e-2 |
| tilted plane wave, sin θ = 0.6 | < 1e-9 | > 0.5 (paraxial error of the phase) |
| Gaussian beam, w0 = 6 µm, z = 15 µm | on-axis amplitude within 1e-3 of the paraxial formula | same; ASM − Fresnel < 1e-3 |

(`tests/test_fresnel.py`.) Conclusions:

- For the DHM objectives the reconstructed fields contain steep angles (NA up to 1.4 at 63x), where the Fresnel
  approximation fails; the angular spectrum method stays the method of the package.
- The Fresnel transfer function is well sampled only for `dx ≥ λ z / L` (`fresnel_tf_valid`); it is a reference for
  small z and paraxial fields.
- Power that falls outside the propagated band of the angular spectrum method is reported since P19.

Further methods of the SPIE Photonics West talk on error-free angular spectrum propagation need the talk material
(not in the repository); they can be added in this module and compared with the same tests.
