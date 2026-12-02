# Physical evaluation protocol

The implementation adapts FAIRChem calculation recipes. The model supplies a conservative
ASE calculator, and the evaluator controls all relaxation, displacement and strain settings.
The submission contract covers scoring and all eight suites. [FAIRChem calculation recipes](https://github.com/facebookresearch/fairchem/tree/a1605489fc8ffe875108721b2c25d08b70375f5b/src/fairchem/core/components/calculate/recipes) · [Submission contract](../contract.md)

Training-fitted elemental offsets must be restored to raw total energy before prediction.
The evaluator uses DFT reference energies and MP2020 corrections when scoring.

## Stability: Matbench Discovery / WBM

Start from unrelaxed WBM geometry. Use FIRE + FrechetCellFilter, `fmax=0.02` eV/Å,
maximum 500 steps, then return raw total energy and relaxed geometry. Trusted
scoring substitutes these in the corresponding `ComputedStructureEntry`, reapplies
MP2020 corrections once, subtracts published elemental reference energies and
divides by atom count.

```
predicted hull distance = published DFT hull distance
                        + predicted formation energy - published DFT formation energy
```

The scorer retains signed distances and classifies structures at or below 0 eV/atom
as stable. It reports F1, precision, recall, confusion counts and hull-distance MAE
(meV/atom) on the full panel and the unique-prototype subset. Undefined metrics are JSON null.

The separate Python 3.11 scoring runtime pins `pymatgen==2023.5.10` to reproduce
the MP2020 reference corrections. [Upstream issue 358](https://github.com/janosh/matbench-discovery/issues/358)

## MDR PBE phonons

Prediction receives geometry, masses, and the supercell and primitive matrices.
Relax the primitive cell at `fmax=0.005`, maximum 500 steps. Reconstruct the unit
cell, use 0.01 Å displacements and `symprec=1e-4`, predict supercell forces, and
fit force constants with Phonopy's traditional solver. No post-fit force-constant
symmetrization or nonanalytic correction is applied.

Maximum and mean frequencies use commensurate q-points, signed frequencies and ASE's
`h × 10^12 / kB` conversion to K. Thermal quantities use a 20×20×20 mesh at 300 K.
Entropy and heat capacity use J/(mol primitive cell K), and free energy uses kJ/mol
primitive cell. The evaluator uses the default imaginary-mode handling.

The published labels use 47.992 K/THz and Phonopy's default density mesh of `100.0`.
Near-zero acoustic modes also affect entropy. The evaluator uses UMA's recipe for
predictions and retains the published targets. [Reference-generation code](https://github.com/hyllios/utils/tree/4e86e82ae2eec3762f66e6228a70f67b69570789/benchmark_ph)

## MP PBE elasticity

Use geometry and the published bulk/shear VRH targets from the pinned
`mp-pbe-elasticity-2025.3.json.gz`. Remove non-geometric site fields from model
inputs. Relax with FIRE/FrechetCellFilter at `fmax=0.02`, maximum 500 steps.
The normal strains are −0.01, −0.005, 0.005 and 0.01. The shear strains are
−0.06, −0.03, 0.03 and 0.06. Each strained structure relaxes internal positions at fixed cell.
Pymatgen fits the elastic tensor using equilibrium stress. The evaluator converts tensile-positive
ASE stress from eV/Å³ to GPa once and reports bulk and shear MAEs separately.
