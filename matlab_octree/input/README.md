# Model staging folder

Drop **one or more** models here, then run either entry point:

```matlab
runOctree()    % uses the newest model here; opens a file dialog if empty
octree()       % same discovery, but fails loudly if nothing is found
```

Supported entries (all geometry is interpreted in **millimetres**):

| Entry | Format |
|---|---|
| `*.step`, `*.stp` | STEP solid (imported via `fegeometry` + `generateMesh`) |
| `*.stl` | Triangular surface mesh (unitless, assumed mm) |
| `*.nii`, `*.nii.gz` | CT volume, bone threshold `options.boneThresholdHU` (default 300 HU) |
| sub-folder | Micro-CT `*.tif` / `*.tiff` slice stack, optional `.info` / `.xtekct` |

Selection rule: the most recently modified supported entry wins. To bypass
discovery entirely, pass an explicit path:

```matlab
runOctree("D:/scans/femur.nii", 7);
octree("D:/cad/impeller.step", 6, struct('visualize', false));
```

Notes

- An empty folder no longer triggers the built-in icosphere; the pipeline
  errors with `octree:InputNotFound`. Set `options.allowProceduralFallback =
  true` if you explicitly want the 50 mm sphere demo.
- STEP/STL carry no reliable unit metadata. Check the printed bounding box in
  the import report before trusting dimensional results.
