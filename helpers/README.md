# Step2Point — Example Usage for Each Script

I guess it would easier to run the code in this case, as the code unavailable contains a lot of parameters. I hope this would be helpful!  

And please ignore the general readme, that one is for the google project mostly() this one should be more useful I hope!

The examples below use 100 GeV negative pions in the CLD detector, with an initial vertex at (0, 2150, 0) mm and an incident direction along the positive Y-axis.

## 1. `generate_hepmc_with_vertex.py`

This script generates particle events in HepMC3 format, with configurable particle types, energies, vertex positions, and incident diretions for DDSim simulations.

### Example

Generate 1,000 negative pions with an energy of 100 GeV:

```bash
python generate_hepmc_with_vertex.py \
    --output CLD_piminus_100GeV_Y2150mm.hepmc \
    --n-events 1000 \
    --pdg-id -211 \
    --energy 100 \
    --energy-mode fixed \
    --fixed-x 0 \
    --fixed-y 2150 \
    --fixed-z 0 \
    --dir-x 0 \
    --dir-y 1 \
    --dir-z 0 \
    --vertex-t 0
```

## 2. `remove_em.py`

This script removes the electromagnetic contributions from the given **EDM4hep ROOT** file, retaining only the non-em shower component. The output file is **EDM4hep ROOT** as well.

### Example

```bash
python remove_em.py \
    CLD_piminus_100GeV_Y2150mm.root \
    CLD_piminus_100GeV_Y2150mm_hadronic.root
```

## 3. `remove_hadronic.py`

Similar as above but remove the hadronic particles.

### Example

```bash
python remove_hadronic.py \
    CLD_piminus_100GeV_Y2150mm.root \
    CLD_piminus_100GeV_Y2150mm_em.root
```

**Note:** The electromagnetic component is defined by PDG IDs 11, -11, and 22 rather than by calorimeter collections.

## 4. `merge.py`

Recombines complementary electromagnetic and hadronic **HDF5** shower datasets event by event. The `root2h5.py` script is here in [step2point](https://gitlab.cern.ch/fastsim/step2point/-/blob/v1.1.0/dataset/root2h5.py?ref_type=tags).

### Example 1: EM-only compression

```bash
python merge.py \
    compressed_em.h5 \
    raw_hadronic.h5 \
    full_em_only.h5
```

### Example 2: Hadronic-only compression

```bash
python merge.py \
    raw_em.h5 \
    compressed_hadronic.h5 \
    full_hadronic_only.h5
```

### Example 3: EM and hadronic compression

```bash
python merge.py \
    compressed_em.h5 \
    compressed_hadronic.h5 \
    full_both.h5
```

**Note:** The two input datasets must contain matching step fields and event IDs. Existing output files may be overwritten.

## 5. `pipeline_compress_em_hadronic.py`

This pipelnie include automates ROOT-to-HDF5 conversion, electromagnetic and hadronic shower speparation, time cuts, components-wise compression, recombination, and shower ovservable comparision.

### Needed Setup

Before running the script, update the following parameters according to your local environment:

```python
STEP2POINT = Path(
    "/path/to/step2point/examples/run_step2point_pipeline.py"
)

ROOT2H5 = Path("/path/to/root2h5.py")

TIME_CUTS = [10.0]

ENERGIES = ["100GeV"]

ALGORITHMS = [
    "identity",
    "merge_within_cell",
    "merge_within_regular_subcell",
    "hdbscan",
]
```

The detector XML paths in `COMPACT_XML` and the `ODD_INSTALL` environment variable also need to be configured.

### Example

```bash
python pipeline_compress_em_hadronic.py
```

### Compression Strategies

| Strategy | EM Component | Hadronic Component |
|---|---|---|
| EM only | Compressed | Original |
| Hadronic only | Original | Compressed |
| EM + Hadronic | Compressed | Compressed |

### Expected Input Directory Structure

```text
.
├── CLD/
│   └── 100GeV/
│       └── CLD_piminus_100GeV_Y2150mm.root
├── ODD/
│   └── 100GeV/
│       └── ODD_piminus_100GeV_Y1250mm.root
└── pipeline_compress_em_hadronic.py
```

**Note:** The current pipeline processes both ODD and CLD by default. Run one time cut at a time, or modify the output filenames to prevent results from different time cuts from being overwritten.

## 6. `inspect_showers.py`

This is a very similar script as it is in [step2point](https://github.com/fast-sim/step2point/blob/main/examples/inspect_showers.py), but allowed to plot for multiple inputs.

### Example

Compare the original dataset with the dataset compressed in both electromagnetic and hadronic components.

```bash
python inspect_showers.py \
    --input \
        CLD_piminus_100GeV_Y2150mm.h5 \
        full_both.h5 \
    --labels \
        "Original" \
        "EM + Hadronic Compressed" \
    --outdir plots \
    --axis 0 1 0 \
    --detector CLD \
    --energy 100GeV \
    --tmax 10 \
    --label full_both \
    --colors "#333333" "#2ca02c"
```

## 7. `map_shift_detector_cells.py`

Maps shower points to sensitive detector cells using DD4hep geometry and optionally applies a global spatial translation to evaluate changes in cell assignments and deposited energy.

### Example 1: Mapping without shifting

```bash
python map_shift_detector_cells.py \
    --input full_both.h5 \
    --output mapped_geometry/full_both_mapped.h5 \
    --compact-xml CLD_o2_v07.xml \
    --shift-mm 0 0 0
```

### Example 2: Mapping with a spatial shift

Apply a 2 mm translation along the X-axis before mapping.

```bash
python map_shift_detector_cells.py \
    --input full_both.h5 \
    --output mapped_geometry/full_both_shifted_x2mm.h5 \
    --compact-xml CLD_o2_v07.xml \
    --original-h5 CLD_piminus_100GeV_Y2150mm.h5 \
    --shift-mm 2 0 0
```

### Example 3: Mapping multiple datasets

```bash
for name in original_100GeV_10ns \
    full_direct \
    full_em_only \
    full_hadronic_only \
    full_both
do
    python map_shift_detector_cells.py \
        --input "${name}.h5" \
        --output "mapped_geometry/${name}_mapped.h5" \
        --compact-xml CLD_o2_v07.xml \
        --shift-mm 0 0 0
done
```

### Notes

- A sourced Key4hep environment is required.
- All spatial coordinates and shifts are specified in millimeters.
- The detector XML must correspond to the input dataset.
- The output file must not already exist.
- The output is a geometry validation artifact rather than a newly simulated EDM4hep shower.
- Automatic shifting to cell edges or corners is not implemented in this version.

## 8. `plot_mapped_cells.py`

Compares mapped shower datasets at the detector-cell level using cell-energy spectra, hit-cell multiplicities, total mapped energies, and event-wise normalized cell-energy differences.

### Example

```bash
python plot_mapped_cells.py \
    --mapped-dir mapped_geometry \
    --outdir plots_mapped_cells
```

### Expected Input Directory Structure

```text
mapped_geometry/
├── original_100GeV_10ns_mapped.h5
├── full_direct_mapped.h5
├── full_em_only_mapped.h5
├── full_hadronic_only_mapped.h5
└── full_both_mapped.h5
```

The direct-compression dataset should be prepared separately using Step2Point.

### Output

- Cell-energy spectrum comparisons
- Hit-cell multiplicity distributions
- Total mapped energy distributions
- Cumulative distribution functions (CDFs) of normalized cell-energy differences
- Event-wise cell-energy comparison CSV files

The normalized cell-energy difference is calculated as:

$$
D = \frac{\sum_i |E_i^{\mathrm{processed}} - E_i^{\mathrm{original}}|}
{\sum_i E_i^{\mathrm{original}}}
$$

where the sum is taken over the union of detector cells in the original and processed showers for each event.

**Note:** The reference filename and comparison tags are currently configured for the 100 GeV dataset with a 10 ns time cut.


## Additional Notes

The examples are intended to provide a starting point for using each script. Additional parameters can be explored using the `--help` option for scripts that support command-line arguments.

Please update the input paths, detector geometry, and environment configuration according to your local installation.

The example commands have been checked against the source code but have not been executed in a Key4hep environment.
