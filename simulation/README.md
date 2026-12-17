# Muon transport and silicon response

This example generates triggered events for the six-station telescope in the empty configuration. It ends at **noiseless, unquantized strip signals**. Noise, clustering and reconstruction are separate stages. The default run needs no experimental data or calibration files.

## Build and run

Start in the source checkout with the Python dependencies in the root `pyproject.toml` installed. The transport executable uses C++17, CMake 3.16 or later and Geant4 with the physics datasets for `FTFP_BERT_EMZ`. Set up the Geant4 runtime environment before launching Python. In particular, `G4LEDATA` must resolve to the matching G4EMLOW directory if it is installed outside the standard data directory. If CMake cannot locate the installation, set `Geant4_DIR` to the directory containing `Geant4Config.cmake`.

```sh
cmake -S simulation/transport -B build/transport -DCMAKE_BUILD_TYPE=Release
cmake --build build/transport --config Release --parallel 2
python -m simulation.run --executable build/transport/alignment_truth --out build/empty --events 1000
```

For a Visual Studio build, use `--executable build/transport/Release/alignment_truth.exe` and ensure the Geant4 DLL directory is on `PATH`. The output directory must be new. Each event count refers to generated primaries. Only a fraction trigger the telescope. The fixed setup identifier (`"setup": "empty"`), the number of triggered events and the selected seeds are recorded in `run.json` upon completion.

The first example uses 10 GeV/c negative muons. To exercise both muon charges with an illustrative spectrum, run

```sh
python -m simulation.spectrum simulation/config/example_flux.csv build/example.csv
python -m simulation.run --executable build/transport/alignment_truth --out build/mixed --events 1000 --seed 2148 --case 0 --spectrum build/example.csv
```

These short examples check the interfaces. For a statistical study use independent events for calibration, alignment and evaluation. The default sparse field solve can require several hundred MB of memory. To limit CPU use, set `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before starting Python.

## Muon spectra

The example CSV contains synthetic numbers. To import measured spectra, supply a CSV with the same header and one row per common momentum interval, in increasing order. Enter the lower and upper bounds in GeV/c, followed by the central positive and negative differential fluxes in the same units. The BESS input can be checked against a numeric fingerprint without distributing the source table.

| Option | Publication | Input |
| --- | --- | --- |
| `--verify bess` | [Motoki et al., Astroparticle Physics 19 (2003)](https://doi.org/10.1016/S0927-6505(02)00195-0), Table 1 | 48 intervals, 0.576–20.552 GeV/c, Tsukuba, panels A and B |

```sh
python -m simulation.spectrum motoki.csv build/bess.csv --verify bess
```

The converter writes momentum bounds, total differential flux and positive-muon fraction. It verifies these four columns after formatting each number to 12 significant digits. The generator samples each bin in proportion to total flux times bin width, then draws momentum uniformly within it. The material and trigger response are applied in Geant4.

## Geometry and weights

The nominal station heights are 0, 100, 200, 450, 600 and 750 mm, with each Y plane 5 mm below its X partner. Positive z points down. The 450 mm downstream lead absorber lies between the last station and the lower scintillator. The trigger requires both plastic scintillators to exceed the energy threshold within a common time window.

* Omit `--case` for nominal poses. The indices 0–99 reproduce the ensemble of displaced geometries. The simulated pose seed is `202721040001 + 100 * case`. The transport seed defaults to `50261001 + 1000 * case`, and the collection seed to the transport seed plus 100000. Override these with `--seed` and `--collection-seed`. When reusing one geometry, change the event seeds between independent samples.
* The study used 60,000 primaries per case with the BESS spectrum. For example, add `--case 0 --events 60000 --spectrum build/bess.csv --use-chip-gains` to a new run.
* A zenith intensity proportional to cos² θ gives a density proportional to cos³ θ per unit solid angle at a horizontal surface. A mixture of a wide cone (20°) and a narrow cone (10° by default) increases trigger efficiency. The narrow cone is chosen with probability 0.9. For angular spectra, weight events by `sampling_weight`, the ratio of the wide-cone density to the proposal density.

## Signal formation

1. Geant4 records local energy deposits from the primary and secondaries. A 6.5 µs integration gate starts with the first trigger deposit. A single Fano fluctuation is drawn for each accepted step. Deposits are split into segments no longer than 2 µm.
2. `field.py` solves a two-dimensional electrostatic problem followed by the backward drift–diffusion equation. The numerical grid spans three implant pitches. The implant absorption probabilities, backplane loss and finite-edge loss sum to unity. All implants have the same DC bias, including floating strips.
3. `electronics.py` couples 767 implant nodes to 384 amplifier inputs through a finite capacitance network. The circuit includes bias recovery, an 80 ns injection interval, CR–RC shaping and a sampled serial driver reset at each 64-channel chip. Bipolar excursions are preserved.
4. Relative chip gains default to unity. `--use-chip-gains` enables `config/relative_gain.csv`. It contains six effective amplitude factors per plane, ordered by increasing channel number. These 72 aggregate factors come from measured cluster charges adjusted for path length, cluster class, incidence direction and acquisition file. They describe relative response and are normalized to an exposure-weighted mean of one.

The model assumes a fully depleted 320 µm silicon sensor at 300 K and uses effective circuit parameters. It omits support structures, detailed guard-ring fields and time-resolved induced currents. The experimental pedestal frames used to model noise in the study are excluded. The generated signal alone cannot reproduce the published residual widths.

## Outputs and tests

| File | Content |
| --- | --- |
| `signal.npz` | `signal_adc` with shape (N, 12, 384), `event_id` and `sampling_weight` for N triggered events. The first channel is centred at −46.343 mm, with 0.242 mm pitch. |
| `reference.npz` | Common nominal `centers_mm`, `rotations` and `measured_axis` for alignment. |
| `truth.npz` | Scoring only. Simulated poses and `event_id`, `truth_valid`, `true_measured_u_mm` and `true_world_xyz_mm`. Missing crossings are NaN. |
| `implants.npy` | Optional `--save-implants` output with shape (N, 12, 767), before the electronics model. |
| `planes.csv`, `transport/` | Simulation inputs and intermediate Geant4 files, including scoring labels. Keep these separate from reconstruction inputs. |

The plane order is X1, Y1, …, X6, Y6. StripAlign uses alternating local measurement axes, while Geant4 always measures local x. A 90° rotation about local z converts each Y plane to the transport convention. Truth is the primary's first forward midplane crossing. Missing planes do not veto an event. Run reconstruction on the signals and nominal reference, then match by run and event ID for scoring. Event IDs restart at zero for each run.

```sh
python -m unittest simulation.test_simulation -v
```

The numerical tests use generated inputs. Set `STRIPALIGN_GEANT4` to the full executable path to run an additional Geant4 test with a displaced geometry. Transport results can vary between Geant4 releases and numerical platforms.
