# Third-Party Notices

This project depends on external projects and assets that are not committed to this repository by default.

## Runtime dependency (cloned locally)

- `unitree_rl_mjlab`
  - Repository: https://github.com/unitreerobotics/unitree_rl_mjlab
  - Local path (default): `vendor/unitree_rl_mjlab`
  - License: Apache License 2.0 (`vendor/unitree_rl_mjlab/LICENCE`)

## Upstream reference code used during development

- `ark_unitree_g1`
  - Repository used as an earlier implementation base/reference during prototyping
  - License: MIT (`LICENSE` in that repository)

## Notes

- `vendor/` is ignored by `.gitignore`; consumers clone dependencies explicitly.
- Review upstream licenses and notices before distributing binaries or bundled assets.
