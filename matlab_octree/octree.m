function [results, tree, metrics] = octree(cadInput, userDepth, options)
%OCTREE Adaptive Hierarchical 3D Octree Partitioning, Voxelization, and Validation.
%
%   RESULTS = OCTREE() executes the octree modeling pipeline on default CAD
%   data, generating a 2:1-balanced (26-neighborhood) pointerless Morton-
%   keyed hash-table octree, computing scientific validation metrics (IoU,
%   Dice, boundary-face Point-to-Triangle Chamfer and Hausdorff distances,
%   per-depth convergence), and rendering publication-grade figures.
%
%   RESULTS = OCTREE(CADINPUT) processes the specified 3D CAD model file
%   (.step, .stp, .stl), NIfTI CT volume (.nii, .nii.gz), micro-CT .tif
%   slice-stack folder (with optional .info/.xtekct metadata), a mesh struct
%   (.vertices, .faces), or procedural geometry at default depth 8.
%
%   RESULTS = OCTREE(CADINPUT, USERDEPTH) constructs the octree up to the
%   specified maximum depth level (1..10) or equivalent grid resolution.
%
%   RESULTS = OCTREE(CADINPUT, USERDEPTH, OPTIONS) customizes execution via
%   a configuration struct (e.g., options.visualize = false).
%
%   RESULTS = OCTREE() without a model scans the staging folder
%   <folder of octree.m>/input (see OPTIONS.inputDir) and uses the most recently
%   modified supported model. When no model is available the call fails with
%   error OCTREE:INPUTNOTFOUND; a procedural test solid is analysed only when
%   OPTIONS.allowProceduralFallback is explicitly true.
%
%   [RESULTS, TREE, METRICS] = OCTREE(...) additionally returns the flat
%   Morton-keyed hash-table octree TREE and validation struct METRICS.
%
%   Theoretical & Algorithmic Basis:
%       1. Gargantini, I. (1982).
%          "Linear Octtrees for Fast Processing of Three-Dimensional Objects."
%          Computer Graphics and Image Processing, 20(4), pp. 365-374.
%       2. Tatarchenko, M., Dosovitskiy, A., & Brox, T. (2017).
%          "Octree Generating Networks: Efficient Convolutional Architectures
%          for High-resolution 3D Outputs." IEEE ICCV, pp. 2107-2115.
%          (3-state adaptive occupancy and Morton Z-order hash addressing)
%       3. Akenine-Moller, T. (2001).
%          "Fast 3D Triangle-Box Overlap Testing."
%          Journal of Graphics Tools, 6(1), pp. 29-33. (13-Axis SAT)
%       4. Jacobson, A., Kavan, L., & Sorkine-Hornung, O. (2013).
%          "Robust Inside-Outside Segmentation using Generalized Winding
%          Numbers." ACM Trans. Graphics (SIGGRAPH), 32(4), 33:1-33:12.
%       5. Bern, M., & Plassmann, P. (2000).
%          "Mesh Generation." Handbook of Computational Geometry, Chap. 6,
%          Elsevier Science B.V., pp. 291-332. (26-neighbor 2:1 balancing)
%
%   Inputs:
%       cadInput  - Filepath (.step, .stp, .stl, .nii, .nii.gz), folder path
%                   containing a micro-CT .tif/.tiff slice stack, mesh struct
%                   (.vertices, .faces), or empty to auto-select a model from
%                   OPTIONS.inputDir (use RUNOCTREE for an interactive dialog).
%                   STL files and mesh structs are unitless and interpreted in
%                   millimeters (mm); STEP and NIfTI/CT inputs are validated by
%                   the importer.
%       userDepth - Target octree depth (1..10) or power-of-2 grid resolution
%                   (16, 32, 64, 128, 256, 512, 1024; mapped via
%                   round(log2(userDepth))). Larger values clamp to 10.
%                   Default: 8.
%       options   - Optional configuration struct:
%                     .visualize     : Logical, render figures (default: true)
%                     .verbose       : Logical, print report (default: true)
%                     .paddingFrac   : Domain padding ratio (default: 0.10)
%                     .slicePlane    : 'x', 'y', or 'z' cutaway (default: 'x')
%                     .sliceRatio    : Cut position along .slicePlane as a
%                                      fraction of the model bounding box
%                                      (0 to 1, default: 0.50)
%                     .annotateSlice : Logical, print the depth level L<d>
%                                      and the cell width in mm inside the
%                                      cells of the cross-section figure
%                                      (default: true)
%                     .exportFigures : Logical, export figures (default: false)
%                     .outputDir     : Export folder path (default: pwd)
%                     .exportMixedForPython : Logical, save Mixed (boundary)
%                                      leaf cells to a .mat file for Python
%                                      surface reconstruction (default: false)
%                     .mixedExportPath : Output .mat file path; when empty,
%                                      uses <outputDir>/<modelName>_mixed_cells.mat
%                     .inputDir      : Staging folder scanned when CADINPUT is
%                                      empty (default: <octree.m>/input)
%                     .allowProceduralFallback : Logical, substitute the built-in
%                                      R = 50 mm icosphere when the model is
%                                      missing or fails to import
%                                      (default: false, i.e. fail loudly)
%                     .compactTree   : 'auto', 'on', or 'off'. Controls whether
%                                      the legacy struct array TREE.nodes is
%                                      materialized alongside compact columnar
%                                      SoA arrays. 'auto' keeps compact arrays
%                                      only when numNodes > 500,000 to prevent
%                                      multi-GB RAM crashes at depths 9-10
%                                      (default: 'auto').
%                     .streamMemoryMB : Target peak working memory (MB) per
%                                      Y-slab during streaming high-depth
%                                      validation (default: 128).
%                     .maxPatchCubes : Maximum cubes per occupancy class drawn
%                                      in Figure 2 (default: 50000).
%                     .maxScatterPoints : Maximum Mixed leaf markers drawn in
%                                      Figure 1(c) (default: 100000).
%
%   Outputs:
%       results   - Summary struct (cadData, tree, metrics, figureHandles, timings).
%       tree      - Pointerless Morton-keyed hash-table octree (nodes, hashMap, leaves).
%       metrics   - Quantitative validation metrics (IoU, Dice, surface-to-surface
%                   Chamfer & Hausdorff in mm, verified 26-neighbor 2:1 balance).
%
%   Example:
%       opts = struct('visualize', false, 'verbose', true);
%       [res, tree, metrics] = octree('input/Elbow_Joint_Region_CT_bone.stl', 7, opts);
%
%       % Auto-discovery from the staging folder (no model argument needed):
%       [res, tree, metrics] = octree('', 6, opts);

    arguments
        cadInput {mustBeValidCadInput} = ""
        userDepth double {mustBeScalarOrEmpty} = []
        options struct {mustBeScalarOrEmpty} = struct()
    end

    %% ---------------------------------------------------------------------
    %% 1. CONSTANTS & SYSTEM CONFIGURATION
    %% ---------------------------------------------------------------------
    STATE_EMPTY  = 0; % Exterior void space
    STATE_FILLED = 1; % Homogeneous solid interior volume
    STATE_MIXED  = 2; % Surface boundary cell intersecting triangle facets

    DEFAULT_MAX_DEPTH    = 8;    % Default depth (256^3); supported range 1..10 (up to 1024^3)
    DEFAULT_PADDING_FRAC = 0.10; % 10% bounding-box padding clearance

    %% ---------------------------------------------------------------------
    %% 2. INPUT PARSING & PARAMETER VALIDATION
    %% ---------------------------------------------------------------------
    tStartPipeline = tic;

    if isempty(userDepth)
        targetDepth = DEFAULT_MAX_DEPTH;
    else
        targetDepth = parseTargetDepth(userDepth);
    end

    if isempty(options)
        options = struct();
    end
    options = applyDefaultOptions(options, DEFAULT_PADDING_FRAC);

    if isEmptyModelInput(cadInput)
        cadInput = resolveInputModel(options);
    end

    if options.verbose
        fprintf('\n=================================================================\n');
        fprintf('    3D ADAPTIVE OCTREE GEOMETRIC MODELER & VALIDATION ENGINE    \n');
        fprintf('     Morton Hash Table | 13-Axis SAT | GWN | 26-Nbr 2:1 Bal.     \n');
        fprintf('=================================================================\n');
        fprintf('[Config] Target Octree Depth : %d (Equivalent Grid: %d^3 = %d voxels)\n', ...
            targetDepth, 2^targetDepth, (2^targetDepth)^3);
    end

    %% ---------------------------------------------------------------------
    %% 3. 3D CAD GEOMETRY INGESTION & TOPOLOGY CHECK
    %% ---------------------------------------------------------------------
    tLoadStart = tic;
    cadData = loadCadGeometry(cadInput, options);
    tLoad = toc(tLoadStart);

    if options.verbose
        fprintf('[Import] Model: %s | Format: %s\n', cadData.modelName, cadData.format);
        fprintf('[Import] Vertices: %d | Triangular Facets: %d | Load Time: %.3f s\n', ...
            cadData.numVertices, cadData.numFaces, tLoad);
        fprintf('[Import] Bounding Box: [%.4g x %.4g x %.4g] mm | Watertight: %s\n', ...
            cadData.extents(1), cadData.extents(2), cadData.extents(3), ...
            string(cadData.isWatertight));
        if cadData.isWatertight
            fprintf('[Import] Exact Mesh Volume: %.4g mm^3 | Surface Area: %.4g mm^2\n', ...
                cadData.meshVolume, cadData.surfaceArea);
        else
            fprintf('[Import] Exact Mesh Volume: NaN (mesh is not watertight) | Area: %.4g mm^2\n', ...
                cadData.surfaceArea);
        end
    end

    %% ---------------------------------------------------------------------
    %% 4. POINTERLESS MORTON HASH-TABLE OCTREE & 26-NEIGHBOR 2:1 BALANCING
    %% ---------------------------------------------------------------------
    if options.verbose
        fprintf('[Octree] Partitioning 3D space (13-axis SAT, clipped normals) up to depth %d...\n', ...
            targetDepth);
    end

    tBuildStart = tic;
    tree = buildAdaptiveOctree(cadData, targetDepth, options.paddingFrac, ...
        STATE_EMPTY, STATE_FILLED, STATE_MIXED, options.verbose);
    tree = finalizeTreeRepresentation(tree, options);
    tBuild = toc(tBuildStart);

    if options.verbose
        fprintf('[Octree] Partitioning + 26-neighbor 2:1 balancing completed in %.3f s\n', tBuild);
        fprintf('[Octree] Hash Entries: %d | Leaves: %d (Empty: %d | Filled: %d | Mixed: %d)\n', ...
            tree.numNodes, tree.numLeaves, ...
            tree.numEmptyLeaves, tree.numFilledLeaves, tree.numMixedLeaves);
        fprintf('[Octree] 2:1 Full 26-Neighborhood Balance Verified: %s (Added %d balance nodes)\n', ...
            string(tree.isBalanced2to1), tree.numBalanceSubdivisions * 8);
    end

    %% ---------------------------------------------------------------------
    %% 5. GARANTINI BASE-8 OCTAL ADDRESS FORMATTING
    %% ---------------------------------------------------------------------
    tMortonStart = tic;
    if ~tree.isCompact
        tree.nodes = populateOctalCodes(tree.nodes, tree.numNodes);
    elseif options.verbose
        fprintf('[Memory] Compact SoA mode active (%d nodes, mode=''%s''); skipped per-node octal char arrays.\n', ...
            tree.numNodes, options.compactTree);
    end
    tMorton = toc(tMortonStart);

    if options.verbose
        fprintf('[Morton] Hash-keyed Z-order & octal addressing finalized in %.4f s\n', tMorton);
    end

    %% ---------------------------------------------------------------------
    %% 6. OPTIONAL BOUNDARY (MIXED) CELL EXPORT FOR PYTHON RECONSTRUCTION
    %% ---------------------------------------------------------------------
    mixedExportFile = '';
    if options.exportMixedForPython
        tExportStart = tic;
        mixedExportFile = exportMixedCellsForPython(tree, cadData, options);
        if options.verbose
            fprintf('[Export] Mixed cells saved to: %s (%.3f s)\n', ...
                mixedExportFile, toc(tExportStart));
        end
    end

    %% ---------------------------------------------------------------------
    %% 7. SCIENTIFIC VALIDATION METRICS (BOUNDARY-FACE SURFACE DISTANCES)
    %% ---------------------------------------------------------------------
    if options.verbose
        fprintf('[Validate] Evaluating IoU, Dice, Boundary-Surface Chamfer, and depth curve...\n');
    end

    tMetricStart = tic;
    metrics = computeValidationMetrics(tree, cadData, targetDepth, options);
    tMetric = toc(tMetricStart);

    tTotal = toc(tStartPipeline);

    %% ---------------------------------------------------------------------
    %% 8. TERMINAL SUMMARY REPORT
    %% ---------------------------------------------------------------------
    if options.verbose
        printConsoleReport(cadData, tree, metrics, targetDepth, tLoad, tBuild, tMetric, tTotal);
    end

    %% ---------------------------------------------------------------------
    %% 9. PUBLICATION-GRADE VISUALIZATION SUITE
    %% ---------------------------------------------------------------------
    figureHandles = struct();
    if options.visualize
        if options.verbose
            fprintf('[Visualize] Rendering publication-grade figures...\n');
        end
        figureHandles = renderVisualizationSuite(cadData, tree, metrics, options);
    end

    %% ---------------------------------------------------------------------
    %% 10. ASSEMBLE OUTPUT STRUCT
    %% ---------------------------------------------------------------------
    results = struct();
    results.cadData       = cadData;
    results.tree          = tree;
    results.metrics       = metrics;
    results.figureHandles = figureHandles;
    results.mixedExportFile = mixedExportFile;
    results.timings       = struct('loadTime', tLoad, 'buildTime', tBuild, ...
                                   'mortonTime', tMorton, 'metricTime', tMetric, ...
                                   'totalPipelineTime', tTotal);
end

%% =========================================================================
%% INPUT VALIDATORS & CONFIGURATION HELPERS
%% =========================================================================

function mustBeValidCadInput(x)
%MUSTBEVALIDCADINPUT Validates cadInput as path string, mesh struct, or empty.
    if isempty(x)
        return;
    end
    isText = (ischar(x) && isrow(x)) || (isstring(x) && isscalar(x));
    isMeshStruct = isstruct(x) && isscalar(x) && ...
        isfield(x, 'vertices') && isfield(x, 'faces');
    if ~(isText || isMeshStruct)
        error('octree:InvalidCadInput', ...
            'cadInput must be a file path, mesh struct (.vertices, .faces), or empty.');
    end
end

function targetDepth = parseTargetDepth(userDepth)
%PARSETARGETDEPTH Validates and maps user depth (1..10) or grid resolution.
%   Depths 1..10 pass through. A power-of-2 grid resolution of 16 or more
%   (16, 32, 64, 128, 256, 512, 1024, ...) maps to its log2 depth. Any other
%   value above 10 is a depth request over the limit and clamps to 10.
    MAX_ALLOWED_DEPTH = 10;
    validateattributes(userDepth, {'numeric'}, {'scalar', 'positive', 'integer', 'finite'});
    value = double(userDepth);
    if value > MAX_ALLOWED_DEPTH
        exponent = log2(value);
        isGridResolution = value >= 16 && abs(exponent - round(exponent)) < 1e-9;
        if isGridResolution
            targetDepth = round(exponent);
        else
            targetDepth = MAX_ALLOWED_DEPTH;
        end
    else
        targetDepth = value;
    end
    targetDepth = max(1, min(MAX_ALLOWED_DEPTH, targetDepth));
end

function options = applyDefaultOptions(userOptions, defaultPadding)
%APPLYDEFAULTOPTIONS Populates missing configuration fields with defaults.
    options = userOptions;
    if ~isfield(options, 'visualize')     || isempty(options.visualize),     options.visualize     = true;           end
    if ~isfield(options, 'verbose')       || isempty(options.verbose),       options.verbose       = true;           end
    if ~isfield(options, 'paddingFrac')   || isempty(options.paddingFrac),   options.paddingFrac   = defaultPadding; end
    if ~isfield(options, 'slicePlane')    || isempty(options.slicePlane),    options.slicePlane    = 'x';            end
    if ~isfield(options, 'sliceRatio')    || isempty(options.sliceRatio),    options.sliceRatio    = 0.50;           end
    if ~isfield(options, 'annotateSlice') || isempty(options.annotateSlice), options.annotateSlice = true;           end
    if ~isfield(options, 'exportFigures') || isempty(options.exportFigures), options.exportFigures = false;          end
    if ~isfield(options, 'outputDir')     || isempty(options.outputDir),     options.outputDir     = pwd;            end
    if ~isfield(options, 'exportMixedForPython') || isempty(options.exportMixedForPython)
        options.exportMixedForPython = false;
    end
    if ~isfield(options, 'mixedExportPath') || isempty(options.mixedExportPath)
        options.mixedExportPath = "";
    end
    if ~isfield(options, 'inputDir')      || isempty(options.inputDir)
        options.inputDir = defaultInputDir();
    end
    if ~isfield(options, 'allowProceduralFallback') || isempty(options.allowProceduralFallback)
        options.allowProceduralFallback = false;
    end
    if ~isfield(options, 'compactTree') || isempty(options.compactTree)
        options.compactTree = 'auto';
    end
    if ~isfield(options, 'streamMemoryMB') || isempty(options.streamMemoryMB)
        options.streamMemoryMB = 128;
    end
    if ~isfield(options, 'maxPatchCubes') || isempty(options.maxPatchCubes)
        options.maxPatchCubes = 50000;
    end
    if ~isfield(options, 'maxScatterPoints') || isempty(options.maxScatterPoints)
        options.maxScatterPoints = 100000;
    end

    % Volumetric CT / micro-CT segmentation & meshing defaults
    if ~isfield(options, 'boneThresholdHU')       || isempty(options.boneThresholdHU),       options.boneThresholdHU       = 300.0;           end
    if ~isfield(options, 'tifInfoPath')           || isempty(options.tifInfoPath),           options.tifInfoPath           = "";              end
    if ~isfield(options, 'tifTargetLabels'),                                                 options.tifTargetLabels       = [];              end
    if ~isfield(options, 'tifIntensityThreshold'),                                           options.tifIntensityThreshold = [];              end
    if ~isfield(options, 'defaultVoxelSpacingMm') || isempty(options.defaultVoxelSpacingMm), options.defaultVoxelSpacingMm = [1.0, 1.0, 1.0]; end
    if ~isfield(options, 'enableCrop')            || isempty(options.enableCrop),            options.enableCrop            = true;            end
    if ~isfield(options, 'roiPaddingVoxels')      || isempty(options.roiPaddingVoxels),      options.roiPaddingVoxels      = 2;               end
    if ~isfield(options, 'downsampleFactor')      || isempty(options.downsampleFactor),      options.downsampleFactor      = 1;               end
    if ~isfield(options, 'enableSmoothing')       || isempty(options.enableSmoothing),       options.enableSmoothing       = true;            end
    if ~isfield(options, 'maxSurfaceFaces')       || isempty(options.maxSurfaceFaces),       options.maxSurfaceFaces       = 40000;           end

    validateattributes(options.paddingFrac, {'numeric'}, ...
        {'scalar', 'nonnegative', 'finite', '<', 2.0});
    validateattributes(options.sliceRatio, {'numeric'}, ...
        {'scalar', '>=', 0, '<=', 1, 'finite'});
    validateattributes(options.streamMemoryMB, {'numeric'}, ...
        {'scalar', 'positive', 'finite', '>=', 8});
    validateattributes(options.maxPatchCubes, {'numeric'}, ...
        {'scalar', 'positive', 'integer', 'finite'});
    validateattributes(options.maxScatterPoints, {'numeric'}, ...
        {'scalar', 'positive', 'integer', 'finite'});
    if islogical(options.compactTree)
        if options.compactTree
            options.compactTree = 'on';
        else
            options.compactTree = 'off';
        end
    else
        options.compactTree = lower(char(string(options.compactTree)));
        if ~ismember(options.compactTree, {'auto', 'on', 'off'})
            error('octree:InvalidCompactTree', ...
                'options.compactTree must be ''auto'', ''on'', ''off'', or logical.');
        end
    end
    options.visualize                = logical(options.visualize);
    options.verbose                  = logical(options.verbose);
    options.annotateSlice            = logical(options.annotateSlice);
    options.exportFigures            = logical(options.exportFigures);
    options.enableCrop               = logical(options.enableCrop);
    options.enableSmoothing          = logical(options.enableSmoothing);
    options.allowProceduralFallback  = logical(options.allowProceduralFallback);
    options.exportMixedForPython     = logical(options.exportMixedForPython);
    options.inputDir                 = string(options.inputDir);
    options.mixedExportPath          = string(options.mixedExportPath);
    options.tifInfoPath              = string(options.tifInfoPath);
end

function inputDir = defaultInputDir()
%DEFAULTINPUTDIR Staging folder scanned for user-supplied models.
    thisFile = mfilename('fullpath');
    if isempty(thisFile)
        baseDir = pwd;
    else
        baseDir = fileparts(thisFile);
    end
    inputDir = string(fullfile(baseDir, 'input'));
end

function cadPath = resolveInputModel(options)
%RESOLVEINPUTMODEL Selects the newest model inside the staging folder.
%
%   Returns "" when the folder is absent or contains no supported model; the
%   caller then either fails loudly or builds the explicitly requested test
%   solid (see HANDLEUNAVAILABLEMODEL).
    cadPath = findOctreeModel(options.inputDir, options.verbose);
end

function tf = isEmptyModelInput(cadInput)
%ISEMPTYMODELINPUT True for empty char/string or whitespace-only model input.
    if isempty(cadInput)
        tf = true;
    elseif ischar(cadInput)
        tf = isempty(strtrim(cadInput));
    elseif isstring(cadInput)
        tf = isscalar(cadInput) && strlength(strtrim(cadInput)) == 0;
    else
        tf = false;
    end
end

function cadData = handleUnavailableModel(cadInput, options)
%HANDLEUNAVAILABLEMODEL Fails loudly or builds the explicitly requested solid.
    if isEmptyModelInput(cadInput)
        requestedName = "<empty input>";
    else
        requestedName = char(string(cadInput));
    end

    if options.allowProceduralFallback
        warning('octree:ProceduralFallback', ...
            ['Model "%s" is unavailable. Analysing the built-in R = 50 mm ' ...
             'icosphere because options.allowProceduralFallback is true.'], ...
            requestedName);
        cadData = generateProceduralCad();
        return;
    end

    error('octree:InputNotFound', ...
        ['No readable model at "%s". Place a .step/.stp/.stl/.nii(.gz) file or ' ...
         'a micro-CT .tif folder in "%s", pass an explicit path, or set ' ...
         'options.allowProceduralFallback to true for the icosphere demo.'], ...
        requestedName, char(options.inputDir));
end

%% =========================================================================
%% CAD GEOMETRY INGESTION, TOPOLOGY & VOLUME CALCULATION
%% =========================================================================

function cadData = loadCadGeometry(cadInput, options)
%LOADCADGEOMETRY Reads STEP, STP, STL, NIfTI (.nii/.nii.gz), TIF-stack folder,
%   or a mesh struct. Produces the procedural solid only when the caller sets
%   options.allowProceduralFallback; otherwise unreadable input raises an error.
    cadData = struct();

    if isstruct(cadInput)
        cadData.vertices = double(cadInput.vertices);
        cadData.faces    = double(cadInput.faces);
        cadData.volTR    = [];
        if isfield(cadInput, 'format')
            cadData.format = cadInput.format;
        else
            cadData.format = 'In-Memory Triangular Mesh';
        end
        if isfield(cadInput, 'modelName')
            cadData.modelName = cadInput.modelName;
        else
            cadData.modelName = 'Custom Mesh Model';
        end
        cadData.filePath = 'memory:struct';
        cadData = finalizeCadProperties(cadData);
        return;
    end

    if ~isempty(cadInput) && isfolder(cadInput)
        cadData = loadTifStackAsSurface(string(cadInput), options);
        cadData = finalizeCadProperties(cadData);
        return;
    end

    if isEmptyModelInput(cadInput) || ~isfile(cadInput)
        cadData = handleUnavailableModel(cadInput, options);
        return;
    end

    cadPathChar = char(cadInput);
    [~, modelName, ext] = fileparts(cadPathChar);
    extLower = lower(ext);
    isNiftiGz = endsWith(lower(cadPathChar), '.nii.gz');

    if strcmp(extLower, '.step') || strcmp(extLower, '.stp')
        try
            feGeom = fegeometry(cadInput);
            feGeom = generateMesh(feGeom, 'GeometricOrder', 'linear');

            elemTet = feGeom.Mesh.Elements(1:4, :)';
            nodeCoords = feGeom.Mesh.Nodes';

            volTR = triangulation(elemTet, nodeCoords);
            faceBnd = freeBoundary(volTR);

            usedIdx = unique(faceBnd(:));
            mapIdx = zeros(size(nodeCoords, 1), 1);
            mapIdx(usedIdx) = (1:numel(usedIdx))';

            cadData.vertices  = nodeCoords(usedIdx, :);
            cadData.faces     = mapIdx(faceBnd);
            cadData.volTR     = volTR;
            cadData.format    = 'STEP Solid (ISO 10303-21)';
            cadData.filePath  = cadPathChar;
            cadData.modelName = modelName;
        catch ME
            if ~options.allowProceduralFallback
                error('octree:StepImportFailed', ...
                    'STEP import failed for "%s": %s', cadPathChar, ME.message);
            end
            warning('octree:StepImportFailed', ...
                ['STEP import failed: %s. Using the icosphere because ' ...
                 'options.allowProceduralFallback is true.'], ...
                ME.message);
            cadData = generateProceduralCad();
            return;
        end

    elseif strcmp(extLower, '.stl')
        try
            stlData = stlread(cadInput);
            cadData.vertices  = double(stlData.Points);
            cadData.faces     = double(stlData.ConnectivityList);
            cadData.volTR     = [];
            cadData.format    = 'Stereolithography (STL)';
            cadData.filePath  = cadPathChar;
            cadData.modelName = modelName;
        catch ME
            if ~options.allowProceduralFallback
                error('octree:StlImportFailed', ...
                    'STL import failed for "%s": %s', cadPathChar, ME.message);
            end
            warning('octree:StlImportFailed', ...
                ['STL import failed: %s. Using the icosphere because ' ...
                 'options.allowProceduralFallback is true.'], ...
                ME.message);
            cadData = generateProceduralCad();
            return;
        end

    elseif strcmp(extLower, '.nii') || isNiftiGz
        cadData = loadNiftiAsSurface(string(cadInput), options);

    else
        error('octree:UnsupportedFormat', ...
            'Unsupported format: %s. Supported: .step, .stp, .stl, .nii, .nii.gz, or TIF folder.', ext);
    end

    cadData = finalizeCadProperties(cadData);
end

function cadData = loadNiftiAsSurface(niftiFilePath, options)
%LOADNIFTIASSURFACE Loads NIfTI CT volume, segments bone, and extracts isosurface.
    volRaw = niftiread(niftiFilePath);
    info   = niftiinfo(niftiFilePath);

    if ndims(volRaw) ~= 3
        error('octree:InvalidVolumeDimensions', ...
            'Expected 3D NIfTI volume, got %dD array.', ndims(volRaw));
    end

    voxelSpacingMm = resolveNiftiSpacingMm(info, options.defaultVoxelSpacingMm);

    if islogical(volRaw)
        boneMask = volRaw;
    else
        boneMask = single(volRaw) >= single(options.boneThresholdHU);
    end

    if ~any(boneMask, 'all')
        error('octree:EmptySegmentation', ...
            'NIfTI bone segmentation is empty at threshold %.2f.', options.boneThresholdHU);
    end

    [vertsMm, faces] = extractVolumeSurfaceMesh(boneMask, voxelSpacingMm, options);

    [~, baseName, ext] = fileparts(char(niftiFilePath));
    if strcmpi(ext, '.gz')
        [~, baseName] = fileparts(baseName);
    end

    cadData = struct();
    cadData.vertices  = double(vertsMm);
    cadData.faces     = double(faces);
    cadData.volTR     = [];
    cadData.format    = 'NIfTI CT Volume';
    cadData.filePath  = char(niftiFilePath);
    cadData.modelName = baseName;
end

function spacingMm = resolveNiftiSpacingMm(info, fallbackSpacing)
%RESOLVENIFTISPACINGMM Extracts physical [dx, dy, dz] spacing in mm from niftiinfo.
    spacingMm = fallbackSpacing;
    if ~isfield(info, 'PixelDimensions') || numel(info.PixelDimensions) < 3
        warning('octree:MissingPixelDimensions', ...
            'NIfTI PixelDimensions unavailable; using fallback spacing.');
        return;
    end

    px = double(info.PixelDimensions(1:3));
    if ~all(isfinite(px) & px > 0)
        warning('octree:InvalidPixelDimensions', ...
            'Invalid NIfTI PixelDimensions; using fallback spacing.');
        return;
    end

    unitScale = 1.0;
    if isfield(info, 'SpaceUnits') && ~isempty(info.SpaceUnits)
        switch lower(string(info.SpaceUnits))
            case {"micrometer", "micrometers", "um"}
                unitScale = 1e-3;
            case {"meter", "meters", "m"}
                unitScale = 1e3;
            otherwise
                unitScale = 1.0;
        end
    end
    spacingMm = px * unitScale;
end

function cadData = loadTifStackAsSurface(tifFolderPath, options)
%LOADTIFSTACKASSURFACE Loads sorted .tif micro-CT slices and optional .info/.xtekct.
    tifEntries = [dir(fullfile(tifFolderPath, '*.tif')); ...
                  dir(fullfile(tifFolderPath, '*.tiff'))];
    if isempty(tifEntries)
        error('octree:NoTifSlices', ...
            'No .tif or .tiff files found in folder: %s', tifFolderPath);
    end

    sliceNames = sortSliceFilenames({tifEntries.name}');
    nSlices = numel(sliceNames);

    firstSlice = imread(fullfile(tifFolderPath, sliceNames{1}));
    if ~ismatrix(firstSlice)
        warning('octree:MultiChannelSlice', ...
            'Multi-channel TIF detected; using channel 1.');
        firstSlice = firstSlice(:, :, 1);
    end

    [nRows, nCols] = size(firstSlice);
    nativeClass = class(firstSlice);
    if islogical(firstSlice)
        volRaw = false(nRows, nCols, nSlices);
    else
        volRaw = zeros(nRows, nCols, nSlices, nativeClass);
    end
    volRaw(:, :, 1) = firstSlice;

    for idx = 2:nSlices
        sliceImg = imread(fullfile(tifFolderPath, sliceNames{idx}));
        if ~ismatrix(sliceImg)
            sliceImg = sliceImg(:, :, 1);
        end
        if ~isequal(size(sliceImg), [nRows, nCols])
            error('octree:InconsistentSliceSize', ...
                'Slice %s dimensions [%d x %d] do not match [%d x %d].', ...
                sliceNames{idx}, size(sliceImg, 1), size(sliceImg, 2), nRows, nCols);
        end
        volRaw(:, :, idx) = sliceImg;
    end

    infoPath = resolveMicroCtInfoFile(tifFolderPath, options.tifInfoPath);
    voxelSpacingMm = parseMicroCtVoxelSpacing(infoPath, options.defaultVoxelSpacingMm);

    boneMask = segmentTifVolume(volRaw, options);
    if ~any(boneMask, 'all')
        error('octree:EmptySegmentation', ...
            'Micro-CT TIF stack segmentation produced an empty mask.');
    end

    [vertsMm, faces] = extractVolumeSurfaceMesh(boneMask, voxelSpacingMm, options);

    [~, folderName] = fileparts(char(tifFolderPath));
    if isempty(folderName)
        folderName = 'MicroCT_TIF_Stack';
    end

    cadData = struct();
    cadData.vertices  = double(vertsMm);
    cadData.faces     = double(faces);
    cadData.volTR     = [];
    cadData.format    = 'Micro-CT TIF Stack';
    cadData.filePath  = char(tifFolderPath);
    cadData.modelName = folderName;
end

function sortedNames = sortSliceFilenames(fileNames)
%SORTSLICEFILENAMES Sorts slice filenames numerically by embedded slice index.
    nFiles = numel(fileNames);
    sliceKeys = zeros(nFiles, 1);
    hasNumericKey = true;

    for idx = 1:nFiles
        tokens = regexp(fileNames{idx}, '(\d+)', 'tokens');
        if isempty(tokens)
            hasNumericKey = false;
            break;
        end
        sliceKeys(idx) = str2double(tokens{end}{1});
    end

    if hasNumericKey
        [~, order] = sortrows([sliceKeys, (1:nFiles)']);
        sortedNames = fileNames(order);
    else
        sortedNames = sort(fileNames);
    end
end

function infoPath = resolveMicroCtInfoFile(tifFolderPath, explicitInfoPath)
%RESOLVEMICROCTINFOFILE Locates .info or .xtekct metadata file if present.
    infoPath = "";
    if strlength(explicitInfoPath) > 0
        if isfile(explicitInfoPath)
            infoPath = explicitInfoPath;
        else
            warning('octree:InfoFileNotFound', ...
                'Specified info file not found: %s', explicitInfoPath);
        end
        return;
    end

    candidates = [dir(fullfile(tifFolderPath, '*.info')); ...
                  dir(fullfile(tifFolderPath, '*.xtekct'))];
    if ~isempty(candidates)
        infoPath = fullfile(tifFolderPath, candidates(1).name);
    end
end

function spacingMm = parseMicroCtVoxelSpacing(infoPath, fallbackSpacing)
%PARSEMICROCTVOXELSPACING Parses [dx, dy, dz] spacing (mm) from .info or .xtekct.
    spacingMm = fallbackSpacing;
    if strlength(infoPath) == 0 || ~isfile(infoPath)
        warning('octree:NoMicroCtMetadata', ...
            'No .info/.xtekct metadata found; using fallback spacing.');
        return;
    end

    rawText = fileread(infoPath);
    lines = splitlines(string(rawText));

    vx = NaN; vy = NaN; vz = NaN;
    isoVal = NaN;
    isMicrons = false;

    for idx = 1:numel(lines)
        ln = strtrim(lines(idx));
        if strlength(ln) == 0 || startsWith(ln, "#") || startsWith(ln, ";")
            continue;
        end

        lnLower = lower(ln);
        if contains(lnLower, "um") || contains(lnLower, "micron") || contains(lnLower, "micrometer")
            isMicrons = true;
        end

        tokX = regexp(ln, '(?i)^\s*(?:VoxelSizeX|dx|PixelSizeX)\s*[:=]\s*([0-9.eE+-]+)', 'tokens', 'once');
        if ~isempty(tokX), vx = str2double(tokX{1}); end

        tokY = regexp(ln, '(?i)^\s*(?:VoxelSizeY|dy|PixelSizeY)\s*[:=]\s*([0-9.eE+-]+)', 'tokens', 'once');
        if ~isempty(tokY), vy = str2double(tokY{1}); end

        tokZ = regexp(ln, '(?i)^\s*(?:VoxelSizeZ|dz|SliceThickness)\s*[:=]\s*([0-9.eE+-]+)', 'tokens', 'once');
        if ~isempty(tokZ), vz = str2double(tokZ{1}); end

        tokIso = regexp(ln, '(?i)^\s*(?:Voxel\s*size|Image\s*Pixel\s*Size[^:=]*|PixelSize)\s*[:=]\s*([0-9.eE+-]+)', 'tokens', 'once');
        if ~isempty(tokIso), isoVal = str2double(tokIso{1}); end
    end

    if isfinite(vx) && isfinite(vy) && isfinite(vz) && vx > 0 && vy > 0 && vz > 0
        spacingMm = [vx, vy, vz];
    elseif isfinite(isoVal) && isoVal > 0
        spacingMm = [isoVal, isoVal, isoVal];
    else
        warning('octree:SpacingParseFailed', ...
            'Could not parse voxel spacing from %s; using fallback spacing.', infoPath);
        return;
    end

    if isMicrons
        spacingMm = spacingMm * 1e-3;
    end
end

function boneMask = segmentTifVolume(volRaw, options)
%SEGMENTTIFVOLUME Segments bone mask via label filtering, threshold, or Otsu.
    if ~isempty(options.tifTargetLabels)
        targetVals = cast(options.tifTargetLabels, 'like', volRaw);
        boneMask = ismember(volRaw, targetVals);
        return;
    end

    if islogical(volRaw)
        boneMask = volRaw;
        return;
    end

    if ~isempty(options.tifIntensityThreshold)
        boneMask = volRaw >= cast(options.tifIntensityThreshold, 'like', volRaw);
        return;
    end

    sampleSlice = volRaw(:, :, max(1, round(size(volRaw, 3) / 2)));
    if max(volRaw, [], 'all') <= 1 && min(volRaw, [], 'all') >= 0 && numel(unique(sampleSlice)) <= 2
        boneMask = volRaw > 0;
    else
        vMin = double(min(volRaw, [], 'all'));
        vMax = double(max(volRaw, [], 'all'));
        if vMax <= vMin
            boneMask = false(size(volRaw));
        else
            normSlice = (double(sampleSlice) - vMin) / (vMax - vMin);
            otsuNorm = graythresh(normSlice);
            threshVal = vMin + otsuNorm * (vMax - vMin);
            boneMask = double(volRaw) >= threshVal;
        end
    end
end

function [vertsMm, faces] = extractVolumeSurfaceMesh(boneMask, voxelSpacingMm, options)
%EXTRACTVOLUMESURFACEMESH Crops, downsamples, smooths, extracts, and scales mesh.
    if options.enableCrop
        [rIdx, cIdx, sIdx] = ind2sub(size(boneMask), find(boneMask));
        pad = max(0, round(options.roiPaddingVoxels));
        rRange = max(1, min(rIdx) - pad):min(size(boneMask, 1), max(rIdx) + pad);
        cRange = max(1, min(cIdx) - pad):min(size(boneMask, 2), max(cIdx) + pad);
        sRange = max(1, min(sIdx) - pad):min(size(boneMask, 3), max(sIdx) + pad);
        boneMask = boneMask(rRange, cRange, sRange);
    end

    ds = max(1, round(options.downsampleFactor));
    if ds > 1
        boneMask = boneMask(1:ds:end, 1:ds:end, 1:ds:end);
        voxelSpacingMm = voxelSpacingMm * ds;
    end

    [nR, nC, nS] = size(boneMask);
    paddedVol = zeros(nR + 2, nC + 2, nS + 2, 'single');
    paddedVol(2:(nR + 1), 2:(nC + 1), 2:(nS + 1)) = single(boneMask);

    if options.enableSmoothing
        scalarVol = smooth3(paddedVol, 'box', 3);
    else
        scalarVol = paddedVol;
    end

    fv = isosurface(scalarVol, 0.5);
    if isempty(fv.vertices) || isempty(fv.faces)
        error('octree:EmptyIsosurface', ...
            'Isosurface extraction produced an empty mesh.');
    end

    if options.maxSurfaceFaces > 0 && size(fv.faces, 1) > options.maxSurfaceFaces
        fv = reducepatch(fv, options.maxSurfaceFaces);
        if isempty(fv.vertices) || isempty(fv.faces)
            error('octree:EmptyReducedMesh', ...
                'Mesh became empty after reducepatch simplification.');
        end
    end

    vertsMm = (fv.vertices - 1.0) .* voxelSpacingMm;
    faces   = fv.faces;
end

function cadData = generateProceduralCad()
%GENERATEPROCEDURALCAD Constructs a watertight procedural icosphere (R = 50 mm).
    radius = 50.0; % mm
    subdivisions = 3; % 642 vertices, 1280 non-degenerate manifold triangles
    [verts, faces] = generateIcosphere(radius, subdivisions);

    cadData = struct();
    cadData.vertices  = verts;
    cadData.faces     = faces;
    cadData.volTR     = [];
    cadData.format    = 'Procedural CAD Solid (R = 50 mm Icosphere)';
    cadData.filePath  = 'builtin:procedural_icosphere';
    cadData.modelName = 'Procedural Sphere Test Model';
    cadData = finalizeCadProperties(cadData);
end

function [verts, faces] = generateIcosphere(radius, subdivisions)
%GENERATEICOSPHERE Builds a watertight, outward-oriented subdivided icosphere.
    phi = (1.0 + sqrt(5.0)) / 2.0;

    rawVerts = [
        -1,  phi,  0;  1,  phi,  0; -1, -phi,  0;  1, -phi,  0; ...
         0, -1,  phi;  0,  1,  phi;  0, -1, -phi;  0,  1, -phi; ...
         phi,  0, -1;  phi,  0,  1; -phi,  0, -1; -phi,  0,  1
    ];
    verts = rawVerts ./ vecnorm(rawVerts, 2, 2);

    faces = [
         1, 12,  6;  1,  6,  2;  1,  2,  8;  1,  8, 11;  1, 11, 12; ...
         2,  6, 10;  6, 12,  5; 12, 11,  3; 11,  8,  7;  8,  2,  9; ...
         4, 10,  5;  4,  5,  3;  4,  3,  7;  4,  7,  9;  4,  9, 10; ...
         5, 10,  6;  3,  5, 12;  7,  3, 11;  9,  7,  8; 10,  9,  2
    ];

    for iter = 1:subdivisions
        nFaces = size(faces, 1);
        edges = [faces(:, [1, 2]); faces(:, [2, 3]); faces(:, [3, 1])];
        sortedEdges = sort(edges, 2);
        [uniqueEdges, ~, edgeMap] = unique(sortedEdges, 'rows');

        midPts = 0.5 * (verts(uniqueEdges(:, 1), :) + verts(uniqueEdges(:, 2), :));
        midPts = midPts ./ vecnorm(midPts, 2, 2);

        nVertsOld = size(verts, 1);
        verts = [verts; midPts]; %#ok<AGROW> % Bounded by subdivisions <= 5

        m1 = nVertsOld + edgeMap(1:nFaces);
        m2 = nVertsOld + edgeMap(nFaces + (1:nFaces));
        m3 = nVertsOld + edgeMap(2 * nFaces + (1:nFaces));

        v1 = faces(:, 1);
        v2 = faces(:, 2);
        v3 = faces(:, 3);

        faces = [
            v1, m1, m3; ...
            v2, m2, m1; ...
            v3, m3, m2; ...
            m1, m2, m3
        ];
    end

    verts = verts * radius;
end

function [vertsClean, facesClean] = weldDuplicateVertices(verts, faces)
%WELDDUPLICATEVERTICES Merges exact duplicate vertices and drops degenerate faces.
    if isempty(verts) || isempty(faces)
        vertsClean = verts;
        facesClean = faces;
        return;
    end

    [vertsClean, ~, ic] = unique(verts, 'rows', 'stable');
    facesMapped = ic(faces);

    isValidFace = (facesMapped(:, 1) ~= facesMapped(:, 2)) & ...
                  (facesMapped(:, 2) ~= facesMapped(:, 3)) & ...
                  (facesMapped(:, 3) ~= facesMapped(:, 1));
    facesClean = facesMapped(isValidFace, :);
end

function cadData = finalizeCadProperties(cadData)
%FINALIZECADPROPERTIES Computes welded topology, bounds, normals, areas, and volume.
    [verts, faces] = weldDuplicateVertices(cadData.vertices, cadData.faces);
    cadData.vertices = verts;
    cadData.faces    = faces;

    if isempty(verts) || isempty(faces)
        error('octree:EmptyGeometry', 'CAD geometry contains no valid vertices or faces.');
    end

    minCorner = min(verts, [], 1);
    maxCorner = max(verts, [], 1);

    cadData.minCorner = minCorner;
    cadData.maxCorner = maxCorner;
    cadData.extents   = maxCorner - minCorner;
    cadData.center    = 0.5 * (minCorner + maxCorner);

    v1 = verts(faces(:, 1), :);
    v2 = verts(faces(:, 2), :);
    v3 = verts(faces(:, 3), :);

    e0 = v2 - v1;
    e1 = v3 - v2;
    e2 = v1 - v3;

    crossVec = cross(e0, v3 - v1, 2);
    crossNorm = vecnorm(crossVec, 2, 2);
    faceAreas = 0.5 * crossNorm;

    safeNorm = crossNorm;
    safeNorm(safeNorm < 1e-15) = 1.0;
    fn = crossVec ./ safeNorm;

    [isWatertight, topoDiag] = checkMeshWatertightness(faces);
    [vol, orientationSign] = calculateMeshVolume(verts, faces, isWatertight);

    cadData.isWatertight    = isWatertight;
    cadData.topoDiagnostics = topoDiag;
    cadData.meshVolume      = vol;
    cadData.orientationSign = orientationSign;
    cadData.surfaceArea     = sum(faceAreas);

    cadData.triangleV1  = v1;
    cadData.triangleV2  = v2;
    cadData.triangleV3  = v3;
    cadData.edge0       = e0;
    cadData.edge1       = e1;
    cadData.edge2       = e2;
    cadData.faceAreas   = faceAreas;
    cadData.faceMin     = min(min(v1, v2), v3);
    cadData.faceMax     = max(max(v1, v2), v3);
    cadData.faceNormals = fn;
    cadData.facePlaneD  = -sum(fn .* v1, 2);
    cadData.numFaces    = size(faces, 1);
    cadData.numVertices = size(verts, 1);
end

function [isWatertight, diagnostics] = checkMeshWatertightness(faces)
%CHECKMESHWATERTIGHTNESS Verifies 2-manifold closed topology and consistent winding.
    if isempty(faces)
        isWatertight = false;
        diagnostics = struct('numBoundaryEdges', 0, 'numNonManifoldEdges', 0, ...
            'numOrientationConflicts', 0);
        return;
    end

    directedEdges = [faces(:, [1, 2]); faces(:, [2, 3]); faces(:, [3, 1])];
    undirectedEdges = sort(directedEdges, 2);

    [~, ~, uIdx] = unique(undirectedEdges, 'rows');
    uCounts = accumarray(uIdx, 1);

    nBoundary = sum(uCounts == 1);
    nNonManifold = sum(uCounts > 2);

    [~, ~, dIdx] = unique(directedEdges, 'rows');
    dCounts = accumarray(dIdx, 1);
    nOrientConflicts = sum(dCounts > 1);

    isWatertight = (nBoundary == 0) && (nNonManifold == 0) && (nOrientConflicts == 0);

    diagnostics = struct( ...
        'numBoundaryEdges', nBoundary, ...
        'numNonManifoldEdges', nNonManifold, ...
        'numOrientationConflicts', nOrientConflicts);
end

function [vol, orientationSign] = calculateMeshVolume(verts, faces, isWatertight)
%CALCULATEMESHVOLUME Divergence-theorem volume after topological watertight check.
    if nargin < 3
        isWatertight = checkMeshWatertightness(faces);
    end

    if ~isWatertight
        warning('octree:MeshNotWatertight', ...
            'Mesh failed topological watertightness check (open boundary or non-manifold edges). Returning NaN volume.');
        vol = NaN;
        orientationSign = 1.0;
        return;
    end

    v1 = verts(faces(:, 1), :);
    v2 = verts(faces(:, 2), :);
    v3 = verts(faces(:, 3), :);

    signedVol = sum(dot(v1, cross(v2, v3, 2), 2)) / 6.0;
    vol = abs(signedVol);

    if signedVol < 0
        orientationSign = -1.0;
    else
        orientationSign = 1.0;
    end
end

%% =========================================================================
%% MORTON BIT-INTERLEAVING & HASH-KEY ADDRESSING (POINTERLESS LINEAR OCTREE)
%% =========================================================================

function key = makeLocationKey(depth, morton)
%MAKELOCATIONKEY Packs (depth, mortonCode) into a unique 64-bit hash key.
%
%   Bits 56..63 encode octree depth (0..18), bits 0..55 encode 3D Morton code.
    key = bitor(bitshift(uint64(depth), 56), uint64(morton));
end

function nodes = populateOctalCodes(nodes, numNodes)
%POPULATEOCTALCODES Assigns Gargantini base-8 octal address strings from Morton keys.
    for idx = 1:numNodes
        d = nodes(idx).depth;
        if d == 0
            nodes(idx).octalCode = '0';
        else
            nodes(idx).octalCode = dec2base(nodes(idx).mortonCode, 8, d);
        end
    end
end

%% =========================================================================
%% ADAPTIVE OCTREE CONSTRUCTION (13-AXIS SAT + CLIPPED NORMALS + HASH TABLE)
%% =========================================================================

function tree = buildAdaptiveOctree(cadData, maxDepth, paddingFrac, ...
    STATE_EMPTY, STATE_FILLED, STATE_MIXED, verboseFlag)
%BUILDADAPTIVEOCTREE Constructs a pointerless Morton-keyed 2:1-balanced octree.
%
%   Uses compact Structure-of-Arrays (SoA) columnar storage (~89 B/node vs
%   ~1.35 KB/node for a struct array) with geometric capacity doubling so
%   depths 9 and 10 fit comfortably in RAM:
%     - Pointerless flat Morton-keyed hash table (no parent/children pointers)
%     - Full 13-axis Separating Axis Theorem (Akenine-Moller 2001)
%     - Exact Sutherland-Hodgman clipped triangle area for Mixed cell normals
%     - Generalized Winding Number / Ray Parity interior classification
%     - Full 26-neighborhood 2:1 balancing (Bern & Plassmann 2000)

    if nargin < 7
        verboseFlag = false;
    end

    maxSpan = max(cadData.extents);
    if maxSpan <= 0
        maxSpan = 1.0;
    end
    boxSize = maxSpan * (1.0 + 2.0 * paddingFrac);
    rootHalfSize = boxSize / 2.0;
    rootCenter = cadData.center;
    rootMin = rootCenter - rootHalfSize;
    rootBounds = [rootMin; rootCenter + rootHalfSize];

    initialCap = 65536;
    keys           = zeros(initialCap, 1, 'uint64');
    mortonCodes    = zeros(initialCap, 1, 'uint64');
    depths         = zeros(initialCap, 1, 'uint8');
    gridIJK        = zeros(initialCap, 3, 'uint16');
    centers        = zeros(initialCap, 3, 'double');
    halfSizes      = zeros(initialCap, 1, 'double');
    states         = zeros(initialCap, 1, 'uint8');
    isLeaf         = false(initialCap, 1);
    surfaceNormals = zeros(initialCap, 3, 'double');
    planeD         = zeros(initialCap, 1, 'double');
    cap            = initialCap;

    keys(1)      = makeLocationKey(0, uint64(0));
    depths(1)    = uint8(0);
    gridIJK(1,:) = uint16([0, 0, 0]);
    centers(1,:) = rootCenter;
    halfSizes(1) = rootHalfSize;
    states(1)    = uint8(STATE_MIXED);
    isLeaf(1)    = false;

    numNodes = 1;
    tBuildStage = tic;
    nextProgressNodes = 500000;

    octBits    = [0, 0, 0;  1, 0, 0;  0, 1, 0;  1, 1, 0; ...
                  0, 0, 1;  1, 0, 1;  0, 1, 1;  1, 1, 1];
    octOffsets = 2 * octBits - 1;
    octBitsU16 = uint16(octBits);

    stackCap  = 1024;
    stack     = zeros(stackCap, 1, 'uint32');
    stackTris = cell(stackCap, 1);
    stack(1)  = uint32(1);
    stackTris{1} = (1:cadData.numFaces)';
    stackPtr  = 1;

    triMin = cadData.faceMin;
    triMax = cadData.faceMax;
    v1All  = cadData.triangleV1;
    v2All  = cadData.triangleV2;
    v3All  = cadData.triangleV3;
    e0All  = cadData.edge0;
    e1All  = cadData.edge1;
    e2All  = cadData.edge2;
    fnAll  = cadData.faceNormals;

    pendingLeafIds = zeros(initialCap, 1, 'uint32');
    pendingCap     = initialCap;
    nPendingLeaves = 0;

    stateEmptyU8  = uint8(STATE_EMPTY);
    stateFilledU8 = uint8(STATE_FILLED);
    stateMixedU8  = uint8(STATE_MIXED);

    while stackPtr > 0
        currIdx  = double(stack(stackPtr));
        candTris = stackTris{stackPtr};
        stackTris{stackPtr} = [];
        stackPtr = stackPtr - 1;

        currDepth  = double(depths(currIdx));
        currCenter = centers(currIdx, :);
        currHalf   = halfSizes(currIdx);
        currMorton = mortonCodes(currIdx);
        currIJK    = gridIJK(currIdx, :);

        childDepth   = currDepth + 1;
        childDepthU8 = uint8(childDepth);
        childHalf    = currHalf / 2.0;
        childOffsets = octOffsets * childHalf;
        satTol       = 1e-12 * max(1.0, childHalf);

        if numNodes + 8 > cap
            newCap = max(cap * 2, numNodes + 8);
            padN   = newCap - cap;
            keys           = [keys;           zeros(padN, 1, 'uint64')]; %#ok<AGROW> % Geometric doubling
            mortonCodes    = [mortonCodes;    zeros(padN, 1, 'uint64')]; %#ok<AGROW> % Geometric doubling
            depths         = [depths;         zeros(padN, 1, 'uint8')];  %#ok<AGROW> % Geometric doubling
            gridIJK        = [gridIJK;        zeros(padN, 3, 'uint16')]; %#ok<AGROW> % Geometric doubling
            centers        = [centers;        zeros(padN, 3, 'double')]; %#ok<AGROW> % Geometric doubling
            halfSizes      = [halfSizes;      zeros(padN, 1, 'double')]; %#ok<AGROW> % Geometric doubling
            states         = [states;         zeros(padN, 1, 'uint8')];  %#ok<AGROW> % Geometric doubling
            isLeaf         = [isLeaf;         false(padN, 1)];           %#ok<AGROW> % Geometric doubling
            surfaceNormals = [surfaceNormals; zeros(padN, 3, 'double')]; %#ok<AGROW> % Geometric doubling
            planeD         = [planeD;         zeros(padN, 1, 'double')]; %#ok<AGROW> % Geometric doubling
            cap = newCap;
        end

        startIdx = numNodes;
        fMinSub  = triMin(candTris, :);
        fMaxSub  = triMax(candTris, :);
        shiftedMorton = bitshift(currMorton, 3);
        parentIJK2    = currIJK * uint16(2);

        for c = 1:8
            childCenter = currCenter + childOffsets(c, :);
            bMin = childCenter - childHalf;
            bMax = childCenter + childHalf;

            overlapAABB = all(fMaxSub >= (bMin - satTol), 2) & ...
                          all(fMinSub <= (bMax + satTol), 2);
            candIdx = candTris(overlapAABB);

            if ~isempty(candIdx)
                isHit = intersectBoxTrianglesSAT(childCenter, childHalf, ...
                    v1All(candIdx, :), v2All(candIdx, :), v3All(candIdx, :), ...
                    e0All(candIdx, :), e1All(candIdx, :), e2All(candIdx, :), ...
                    fnAll(candIdx, :), satTol);
                activeTris = candIdx(isHit);
            else
                activeTris = [];
            end

            childMorton  = bitor(shiftedMorton, uint64(c - 1));
            childKey     = makeLocationKey(childDepth, childMorton);
            childSlotIdx = startIdx + c;

            keys(childSlotIdx)        = childKey;
            mortonCodes(childSlotIdx) = childMorton;
            depths(childSlotIdx)      = childDepthU8;
            gridIJK(childSlotIdx, :)  = parentIJK2 + octBitsU16(c, :);
            centers(childSlotIdx, :)  = childCenter;
            halfSizes(childSlotIdx)   = childHalf;

            if isempty(activeTris)
                isLeaf(childSlotIdx) = true;
                nPendingLeaves = nPendingLeaves + 1;
                if nPendingLeaves > pendingCap
                    newPendingCap  = pendingCap * 2;
                    pendingLeafIds = [pendingLeafIds; zeros(newPendingCap - pendingCap, 1, 'uint32')]; %#ok<AGROW> % Geometric doubling
                    pendingCap     = newPendingCap;
                end
                pendingLeafIds(nPendingLeaves) = uint32(childSlotIdx);
            else
                states(childSlotIdx) = stateMixedU8;
                if childDepth >= maxDepth
                    isLeaf(childSlotIdx) = true;
                    nVec = computeAreaWeightedNormal( ...
                        activeTris, childCenter, childHalf, cadData);
                    surfaceNormals(childSlotIdx, :) = nVec;
                    planeD(childSlotIdx) = -dot(nVec, childCenter);
                else
                    isLeaf(childSlotIdx) = false;
                    stackPtr = stackPtr + 1;
                    if stackPtr > stackCap
                        newStackCap = stackCap * 2;
                        stack       = [stack; zeros(newStackCap - stackCap, 1, 'uint32')]; %#ok<AGROW> % Geometric doubling
                        stackTris   = [stackTris; cell(newStackCap - stackCap, 1)];        %#ok<AGROW> % Geometric doubling
                        stackCap    = newStackCap;
                    end
                    stack(stackPtr)     = uint32(childSlotIdx);
                    stackTris{stackPtr} = activeTris;
                end
            end
        end

        numNodes = startIdx + 8;
        isLeaf(currIdx) = false;

        if verboseFlag && maxDepth >= 9 && numNodes >= nextProgressNodes
            fprintf('[Octree]   Subdivision progress: %d nodes (%d homogeneous leaves, %.1f s)\n', ...
                numNodes, nPendingLeaves, toc(tBuildStage));
            nextProgressNodes = nextProgressNodes + 500000;
        end
    end

    clear stack stackTris;

    if verboseFlag
        fprintf('[Octree]   Topology subdivision: %d nodes, %d homogeneous leaves (%.2f s)\n', ...
            numNodes, nPendingLeaves, toc(tBuildStage));
        tBuildStage = tic;
    end

    % Trim SoA arrays before classification to reduce peak RAM
    keys           = keys(1:numNodes);
    mortonCodes    = mortonCodes(1:numNodes);
    depths         = depths(1:numNodes);
    gridIJK        = gridIJK(1:numNodes, :);
    centers        = centers(1:numNodes, :);
    halfSizes      = halfSizes(1:numNodes);
    states         = states(1:numNodes);
    isLeaf         = isLeaf(1:numNodes);
    surfaceNormals = surfaceNormals(1:numNodes, :);
    planeD         = planeD(1:numNodes);

    % Batch classify all homogeneous leaves via Ray Parity / GWN / volTR
    if nPendingLeaves > 0
        pendingIds  = pendingLeafIds(1:nPendingLeaves);
        pendingPts  = centers(pendingIds, :);
        insideFlags = isPointInsideSolid(pendingPts, cadData);
        states(pendingIds(insideFlags))  = stateFilledU8;
        states(pendingIds(~insideFlags)) = stateEmptyU8;
        clear pendingPts insideFlags pendingIds;
    end
    clear pendingLeafIds;

    if verboseFlag
        fprintf('[Octree]   Leaf inside/outside classification (%.2f s)\n', toc(tBuildStage));
        tBuildStage = tic;
    end

    % Build Morton-keyed hash table (uint64 key -> uint32 node index)
    hashMap = dictionary(keys, uint32(1:numNodes)');

    tree = struct();
    tree.keys           = keys;
    tree.mortonCodes    = mortonCodes;
    tree.depths         = depths;
    tree.gridIJK        = gridIJK;
    tree.centers        = centers;
    tree.halfSizes      = halfSizes;
    tree.states         = states;
    tree.isLeaf         = isLeaf;
    tree.surfaceNormals = surfaceNormals;
    tree.planeD         = planeD;
    tree.nodes          = struct([]);
    tree.isCompact      = true;
    tree.hashMap        = hashMap;
    tree.numNodes       = numNodes;
    tree.maxDepth       = maxDepth;
    tree.rootCenter     = rootCenter;
    tree.rootSize       = boxSize;
    tree.rootBounds     = rootBounds;
    tree.stateEmpty     = STATE_EMPTY;
    tree.stateFilled    = STATE_FILLED;
    tree.stateMixed     = STATE_MIXED;
    tree.octBits        = octBits;
    tree.octOffsets     = octOffsets;

    clear keys mortonCodes depths gridIJK centers halfSizes states isLeaf ...
          surfaceNormals planeD hashMap;

    if verboseFlag
        fprintf('[Octree]   Morton hash table built (%.2f s)\n', toc(tBuildStage));
        tBuildStage = tic;
    end

    % Enforce full 26-neighborhood (face, edge, corner) 2:1 balancing via hash table
    tree = balanceOctree2to1(tree, cadData, verboseFlag);
    tree = extractTreeLeaves(tree);
    if verboseFlag
        fprintf('[Octree]   26-neighbor 2:1 balancing (%.2f s)\n', toc(tBuildStage));
        tBuildStage = tic;
    end
    tree.isBalanced2to1 = verifyOctree2to1Balance(tree);
    if verboseFlag
        fprintf('[Octree]   Balance verification (%.2f s)\n', toc(tBuildStage));
    end
end

function tree = finalizeTreeRepresentation(tree, options)
%FINALIZETREEREPRESENTATION Optionally materializes legacy struct array tree.nodes.
%   When options.compactTree is 'auto' (default), materializes tree.nodes only
%   for numNodes <= 500,000 so depth 9-10 runs never explode RAM with ~1.35 KB
%   per-struct overhead.
    COMPACT_NODE_THRESHOLD = 500000;

    switch options.compactTree
        case 'on'
            useCompact = true;
        case 'off'
            useCompact = false;
        otherwise
            useCompact = tree.numNodes > COMPACT_NODE_THRESHOLD;
    end

    tree.isCompact = useCompact;
    if useCompact
        tree.nodes = struct([]);
        return;
    end

    n = tree.numNodes;
    keyCell    = num2cell(tree.keys);
    depthCell  = num2cell(double(tree.depths));
    ijkCell    = num2cell(double(tree.gridIJK), 2);
    ctrCell    = num2cell(tree.centers, 2);
    halfCell   = num2cell(tree.halfSizes);
    sizeCell   = num2cell(2.0 * tree.halfSizes);
    stateCell  = num2cell(double(tree.states));
    leafCell   = num2cell(tree.isLeaf);
    mortonCell = num2cell(tree.mortonCodes);
    octalCell  = repmat({''}, n, 1);
    normCell   = num2cell(tree.surfaceNormals, 2);
    planeCell  = num2cell(tree.planeD);
    triCell    = cell(n, 1);

    tree.nodes = struct( ...
        'key',           keyCell, ...
        'depth',         depthCell, ...
        'gridIJK',       ijkCell, ...
        'center',        ctrCell, ...
        'halfSize',      halfCell, ...
        'size',          sizeCell, ...
        'state',         stateCell, ...
        'isLeaf',        leafCell, ...
        'mortonCode',    mortonCell, ...
        'octalCode',     octalCell, ...
        'surfaceNormal', normCell, ...
        'planeD',        planeCell, ...
        'triIndices',    triCell);
end

function isIntersecting = intersectBoxTrianglesSAT(boxCenter, boxHalf, ...
    v1, v2, v3, e0, e1, e2, fn, tol)
%INTERSECTBOXTRIANGLESSAT Exact 13-axis Separating Axis Theorem test (Akenine-Moller 2001).
    arguments
        boxCenter (1,3) double
        boxHalf (1,1) double
        v1 (:,3) double
        v2 (:,3) double
        v3 (:,3) double
        e0 (:,3) double
        e1 (:,3) double
        e2 (:,3) double
        fn (:,3) double
        tol (1,1) double = 1e-12
    end

    nTris = size(v1, 1);
    if nTris == 0
        isIntersecting = false(0, 1);
        return;
    end

    u0 = v1 - boxCenter;
    u1 = v2 - boxCenter;
    u2 = v3 - boxCenter;

    % Axes 1-3: Box face normals (AABB overlap)
    triMinX = min(min(u0(:, 1), u1(:, 1)), u2(:, 1));
    triMaxX = max(max(u0(:, 1), u1(:, 1)), u2(:, 1));
    triMinY = min(min(u0(:, 2), u1(:, 2)), u2(:, 2));
    triMaxY = max(max(u0(:, 2), u1(:, 2)), u2(:, 2));
    triMinZ = min(min(u0(:, 3), u1(:, 3)), u2(:, 3));
    triMaxZ = max(max(u0(:, 3), u1(:, 3)), u2(:, 3));

    bound = boxHalf + tol;
    isIntersecting = (triMaxX >= -bound) & (triMinX <= bound) & ...
                     (triMaxY >= -bound) & (triMinY <= bound) & ...
                     (triMaxZ >= -bound) & (triMinZ <= bound);

    if ~any(isIntersecting)
        return;
    end

    % Axis 4: Triangle plane normal
    planeDist = abs(sum(fn .* u0, 2));
    projRadius = boxHalf * sum(abs(fn), 2) + tol;
    isIntersecting = isIntersecting & (planeDist <= projRadius);

    if ~any(isIntersecting)
        return;
    end

    % Axes 5-13: 9 cross products of box unit axes with triangle edges
    edgesCell = {e0, e1, e2};
    for eIdx = 1:3
        edgeVec = edgesCell{eIdx};
        fx = edgeVec(:, 1);
        fy = edgeVec(:, 2);
        fz = edgeVec(:, 3);

        p0 = -fz .* u0(:, 2) + fy .* u0(:, 3);
        p1 = -fz .* u1(:, 2) + fy .* u1(:, 3);
        p2 = -fz .* u2(:, 2) + fy .* u2(:, 3);
        rad = boxHalf * (abs(fz) + abs(fy)) + tol;
        isIntersecting = isIntersecting & ...
            (min(min(p0, p1), p2) <= rad) & (max(max(p0, p1), p2) >= -rad);

        p0 = fz .* u0(:, 1) - fx .* u0(:, 3);
        p1 = fz .* u1(:, 1) - fx .* u1(:, 3);
        p2 = fz .* u2(:, 1) - fx .* u2(:, 3);
        rad = boxHalf * (abs(fz) + abs(fx)) + tol;
        isIntersecting = isIntersecting & ...
            (min(min(p0, p1), p2) <= rad) & (max(max(p0, p1), p2) >= -rad);

        p0 = -fy .* u0(:, 1) + fx .* u0(:, 2);
        p1 = -fy .* u1(:, 1) + fx .* u1(:, 2);
        p2 = -fy .* u2(:, 1) + fx .* u2(:, 2);
        rad = boxHalf * (abs(fy) + abs(fx)) + tol;
        isIntersecting = isIntersecting & ...
            (min(min(p0, p1), p2) <= rad) & (max(max(p0, p1), p2) >= -rad);

        if ~any(isIntersecting)
            return;
        end
    end
end

function avgNormal = computeAreaWeightedNormal(activeTris, cellCenter, cellHalf, cadData)
%COMPUTEAREAWEIGHTEDNORMAL Computes surface normal weighted by triangle area
%   clipped exactly to the voxel AABB via 3D Sutherland-Hodgman clipping.
    if isempty(activeTris)
        avgNormal = [0.0, 0.0, 1.0];
        return;
    end

    bMin = cellCenter - cellHalf;
    bMax = cellCenter + cellHalf;
    nTris = numel(activeTris);
    clippedAreas = zeros(nTris, 1);

    v1All = cadData.triangleV1;
    v2All = cadData.triangleV2;
    v3All = cadData.triangleV3;
    fMinAll = cadData.faceMin;
    fMaxAll = cadData.faceMax;
    clipTol = 1e-12 * max(1.0, cellHalf);

    for k = 1:nTris
        tId = activeTris(k);
        if all(fMinAll(tId, :) >= bMin) && all(fMaxAll(tId, :) <= bMax)
            clippedAreas(k) = cadData.faceAreas(tId);
        else
            clippedAreas(k) = computeClippedTriangleArea( ...
                v1All(tId, :), v2All(tId, :), v3All(tId, :), bMin, bMax, clipTol);
        end
    end

    if sum(clippedAreas) > 1e-15
        weights = clippedAreas;
    else
        weights = cadData.faceAreas(activeTris);
    end

    weightedVec = sum(cadData.faceNormals(activeTris, :) .* weights, 1);
    normLen = norm(weightedVec);

    if normLen > 1e-12
        avgNormal = weightedVec / normLen;
    else
        [~, bestIdx] = max(weights);
        avgNormal = cadData.faceNormals(activeTris(bestIdx), :);
        fallbackLen = norm(avgNormal);
        if fallbackLen > 1e-12
            avgNormal = avgNormal / fallbackLen;
        else
            avgNormal = [0.0, 0.0, 1.0];
        end
    end
end

function area = computeClippedTriangleArea(v1, v2, v3, bMin, bMax, tol)
%COMPUTECLIPPEDTRIANGLEAREA Exact area of triangle clipped against an AABB.
%
%   Uses 3D Sutherland-Hodgman polygon clipping across all 6 AABB half-spaces.
    poly = [v1; v2; v3];

    for axis = 1:3
        poly = clipPolygonHalfSpace(poly, axis, bMin(axis), true, tol);
        if size(poly, 1) < 3
            area = 0.0;
            return;
        end
        poly = clipPolygonHalfSpace(poly, axis, bMax(axis), false, tol);
        if size(poly, 1) < 3
            area = 0.0;
            return;
        end
    end

    p0 = poly(1, :);
    eA = poly(2:(end - 1), :) - p0;
    eB = poly(3:end, :) - p0;
    area = 0.5 * norm(sum(cross(eA, eB, 2), 1));
end

function outPoly = clipPolygonHalfSpace(poly, axis, boundVal, keepGreater, tol)
%CLIPPOLYGONHALFSPACE Clips a convex 3D polygon against one axis-aligned plane.
    nVerts = size(poly, 1);
    vals = poly(:, axis);

    if keepGreater
        inside = vals >= (boundVal - tol);
    else
        inside = vals <= (boundVal + tol);
    end

    if all(inside)
        outPoly = poly;
        return;
    end
    if ~any(inside)
        outPoly = zeros(0, 3);
        return;
    end

    outPoly = zeros(2 * nVerts, 3);
    count = 0;

    for i = 1:nVerts
        j = i + 1;
        if j > nVerts
            j = 1;
        end

        pI = poly(i, :);
        pJ = poly(j, :);
        inI = inside(i);
        inJ = inside(j);

        if inI && inJ
            count = count + 1;
            outPoly(count, :) = pJ;
        elseif inI && ~inJ
            denom = pJ(axis) - pI(axis);
            if abs(denom) > 1e-15
                tParam = max(0.0, min(1.0, (boundVal - pI(axis)) / denom));
                count = count + 1;
                outPoly(count, :) = pI + tParam * (pJ - pI);
            end
        elseif ~inI && inJ
            denom = pJ(axis) - pI(axis);
            if abs(denom) > 1e-15
                tParam = max(0.0, min(1.0, (boundVal - pI(axis)) / denom));
                count = count + 1;
                outPoly(count, :) = pI + tParam * (pJ - pI);
            end
            count = count + 1;
            outPoly(count, :) = pJ;
        end
    end

    outPoly = outPoly(1:count, :);
end

%% =========================================================================
%% BERN & PLASSMANN (2000) 26-NEIGHBOR 2:1 BALANCING (MORTON HASH TABLE)
%% =========================================================================

function tree = balanceOctree2to1(tree, cadData, verboseFlag)
%BALANCEOCTREE2TO1 Enforces the 2:1 size-ratio rule across all 26 neighbors
%   (faces, edges, and corners) using batched algebraic Morton hash-table lookups
%   directly on compact Structure-of-Arrays (SoA) buffers.
    if nargin < 3
        verboseFlag = false;
    end

    maxDepth = tree.maxDepth;
    if maxDepth < 2
        tree.numBalanceSubdivisions = 0;
        return;
    end

    keys           = tree.keys;
    mortonCodes    = tree.mortonCodes;
    depths         = tree.depths;
    gridIJK        = tree.gridIJK;
    centers        = tree.centers;
    halfSizes      = tree.halfSizes;
    states         = tree.states;
    isLeaf         = tree.isLeaf;
    surfaceNormals = tree.surfaceNormals;
    planeD         = tree.planeD;
    hashMap        = tree.hashMap;
    numNodes       = tree.numNodes;
    cap            = numel(keys);

    % Detach duplicate references from tree before in-place growth
    tree.keys = []; tree.mortonCodes = []; tree.depths = []; tree.gridIJK = [];
    tree.centers = []; tree.halfSizes = []; tree.states = []; tree.isLeaf = [];
    tree.surfaceNormals = []; tree.planeD = []; tree.hashMap = dictionary();

    BALANCE_CHUNK = 65536;
    nSubdiv = 0;

    % All 7 parent-level exit directions for octant sign s = 2*bit - 1:
    % 3 faces + 3 edges + 1 corner (complete 26-neighborhood)
    exitMasks = int32([
        1, 0, 0; ...
        0, 1, 0; ...
        0, 0, 1; ...
        1, 1, 0; ...
        1, 0, 1; ...
        0, 1, 1; ...
        1, 1, 1
    ]);

    octBitsU16 = uint16(tree.octBits);
    octOffsets = tree.octOffsets;
    stateEmptyU8  = uint8(tree.stateEmpty);
    stateFilledU8 = uint8(tree.stateFilled);
    stateMixedU8  = uint8(tree.stateMixed);

    for d = maxDepth:-1:2
        parentGridRes = int32(2^(d - 1));
        levelNodeIds  = find(depths(1:numNodes) == uint8(d));
        nLevel = numel(levelNodeIds);
        if nLevel == 0
            continue;
        end

        missingMortonsCells = cell(ceil(nLevel / BALANCE_CHUNK), 1);
        nChunks = 0;

        for s0 = 1:BALANCE_CHUNK:nLevel
            e0 = min(nLevel, s0 + BALANCE_CHUNK - 1);
            chunkIds = levelNodeIds(s0:e0);
            uIJK     = int32(gridIJK(chunkIds, :));
            pIJK     = bitshift(uIJK, -1);
            octBit   = uIJK - 2 * pIJK;
            signVec  = 2 * octBit - 1;

            chunkMissing = cell(7, 1);
            for m = 1:7
                nbrParentIJK = pIJK + signVec .* exitMasks(m, :);
                inBounds = nbrParentIJK(:, 1) >= 0 & nbrParentIJK(:, 1) < parentGridRes & ...
                           nbrParentIJK(:, 2) >= 0 & nbrParentIJK(:, 2) < parentGridRes & ...
                           nbrParentIJK(:, 3) >= 0 & nbrParentIJK(:, 3) < parentGridRes;
                if ~any(inBounds)
                    continue;
                end
                nbrMorton = encodeMorton3DVec(nbrParentIJK(inBounds, :), d - 1);
                nbrKeys   = makeLocationKey(d - 1, nbrMorton);
                isAbsent  = ~isKey(hashMap, nbrKeys);
                if any(isAbsent)
                    chunkMissing{m} = nbrMorton(isAbsent);
                end
            end

            allChunkMissing = vertcat(chunkMissing{:});
            if ~isempty(allChunkMissing)
                nChunks = nChunks + 1;
                missingMortonsCells{nChunks} = unique(allChunkMissing);
            end
        end

        if nChunks == 0
            continue;
        end
        missingMortons = unique(vertcat(missingMortonsCells{1:nChunks}));
        clear missingMortonsCells;

        % Descend Morton prefix keys top-down (0..d-2), subdividing missing leaves in batch
        nAddedAtDepth = 0;
        for lvl = 0:(d - 2)
            shiftBits    = -3 * ((d - 1) - lvl);
            prefixMorton = unique(bitshift(missingMortons, shiftBits));
            prefixKeys   = makeLocationKey(lvl, prefixMorton);
            currIds      = double(hashMap(prefixKeys));
            leafIds      = currIds(isLeaf(currIds));
            if isempty(leafIds)
                continue;
            end

            nBatch = numel(leafIds);
            needed = numNodes + 8 * nBatch;
            if needed > cap
                newCap = max(cap * 2, needed);
                padN   = newCap - cap;
                keys           = [keys;           zeros(padN, 1, 'uint64')]; %#ok<AGROW> % Geometric doubling
                mortonCodes    = [mortonCodes;    zeros(padN, 1, 'uint64')]; %#ok<AGROW> % Geometric doubling
                depths         = [depths;         zeros(padN, 1, 'uint8')];  %#ok<AGROW> % Geometric doubling
                gridIJK        = [gridIJK;        zeros(padN, 3, 'uint16')]; %#ok<AGROW> % Geometric doubling
                centers        = [centers;        zeros(padN, 3, 'double')]; %#ok<AGROW> % Geometric doubling
                halfSizes      = [halfSizes;      zeros(padN, 1, 'double')]; %#ok<AGROW> % Geometric doubling
                states         = [states;         zeros(padN, 1, 'uint8')];  %#ok<AGROW> % Geometric doubling
                isLeaf         = [isLeaf;         false(padN, 1)];           %#ok<AGROW> % Geometric doubling
                surfaceNormals = [surfaceNormals; zeros(padN, 3, 'double')]; %#ok<AGROW> % Geometric doubling
                planeD         = [planeD;         zeros(padN, 1, 'double')]; %#ok<AGROW> % Geometric doubling
                cap = newCap;
            end

            slotRange    = (numNodes + 1):(numNodes + 8 * nBatch);
            childDepth   = lvl + 1;
            childDepthU8 = uint8(childDepth);
            cOct         = repmat((0:7)', nBatch, 1);
            cOctIdx      = cOct + 1;
            pRep         = reshape(repelem(leafIds, 8), [], 1);

            pMorton = bitshift(mortonCodes(pRep), 3);
            cMorton = bitor(pMorton, uint64(cOct));
            cKeys   = makeLocationKey(childDepth, cMorton);
            cHalf   = halfSizes(pRep) / 2.0;
            cCtr    = centers(pRep, :) + octOffsets(cOctIdx, :) .* cHalf;
            cIJK    = gridIJK(pRep, :) * uint16(2) + octBitsU16(cOctIdx, :);
            pStates = states(pRep);

            keys(slotRange)        = cKeys;
            mortonCodes(slotRange) = cMorton;
            depths(slotRange)      = childDepthU8;
            gridIJK(slotRange, :)  = cIJK;
            centers(slotRange, :)  = cCtr;
            halfSizes(slotRange)   = cHalf;
            states(slotRange)      = pStates;
            isLeaf(slotRange)      = true;

            % Defensive fallback for any coarse Mixed leaf (rare; standard build splits Mixed to maxDepth)
            mixedPos = find(pStates == stateMixedU8);
            if ~isempty(mixedPos)
                for q = 1:numel(mixedPos)
                    slotId = slotRange(mixedPos(q));
                    cCenter = centers(slotId, :);
                    cH      = halfSizes(slotId);
                    bMin    = cCenter - cH;
                    bMax    = cCenter + cH;
                    satTol  = 1e-12 * max(1.0, cH);
                    overlapAABB = all(cadData.faceMax >= (bMin - satTol), 2) & ...
                                  all(cadData.faceMin <= (bMax + satTol), 2);
                    candIdx = find(overlapAABB);
                    if ~isempty(candIdx)
                        isHit = intersectBoxTrianglesSAT(cCenter, cH, ...
                            cadData.triangleV1(candIdx, :), cadData.triangleV2(candIdx, :), ...
                            cadData.triangleV3(candIdx, :), cadData.edge0(candIdx, :), ...
                            cadData.edge1(candIdx, :), cadData.edge2(candIdx, :), ...
                            cadData.faceNormals(candIdx, :), satTol);
                        activeTris = candIdx(isHit);
                    else
                        activeTris = [];
                    end
                    if isempty(activeTris)
                        if isPointInsideSolid(cCenter, cadData)
                            states(slotId) = stateFilledU8;
                        else
                            states(slotId) = stateEmptyU8;
                        end
                    else
                        states(slotId) = stateMixedU8;
                        nVec = computeAreaWeightedNormal(activeTris, cCenter, cH, cadData);
                        surfaceNormals(slotId, :) = nVec;
                        planeD(slotId) = -dot(nVec, cCenter);
                    end
                end
            end

            hashMap(cKeys)  = uint32(slotRange(:));
            isLeaf(leafIds) = false;
            numNodes        = numNodes + 8 * nBatch;
            nSubdiv         = nSubdiv + nBatch;
            nAddedAtDepth   = nAddedAtDepth + nBatch;
        end

        if verboseFlag && maxDepth >= 9 && nAddedAtDepth > 0
            fprintf('[Octree]   Balance level %d -> added %d nodes (total %d)\n', ...
                d, nAddedAtDepth * 8, numNodes);
        end
    end

    tree.keys                   = keys(1:numNodes);
    tree.mortonCodes            = mortonCodes(1:numNodes);
    tree.depths                 = depths(1:numNodes);
    tree.gridIJK                = gridIJK(1:numNodes, :);
    tree.centers                = centers(1:numNodes, :);
    tree.halfSizes              = halfSizes(1:numNodes);
    tree.states                 = states(1:numNodes);
    tree.isLeaf                 = isLeaf(1:numNodes);
    tree.surfaceNormals         = surfaceNormals(1:numNodes, :);
    tree.planeD                 = planeD(1:numNodes);
    tree.hashMap                = hashMap;
    tree.numNodes               = numNodes;
    tree.numBalanceSubdivisions = nSubdiv;
end

function isBalanced = verifyOctree2to1Balance(tree)
%VERIFYOCTREE2TO1BALANCE Independently verifies 2:1 balance across all 26 neighbors
%   (face, edge, and corner adjacency) via chunked Morton hash-table lookups.
    hashMap  = tree.hashMap;
    maxDepth = tree.maxDepth;
    depths   = tree.depths;
    isLeaf   = tree.isLeaf;
    gridIJK  = tree.gridIJK;

    isBalanced = true;
    if maxDepth < 2
        return;
    end

    candidateIds = find(isLeaf & (depths <= uint8(maxDepth - 1)));
    if isempty(candidateIds)
        return;
    end

    % Touching cells at level d+1: axis offsets -1..2 without the own 2x2x2 block
    [ox, oy, oz] = ndgrid(-1:2, -1:2, -1:2);
    offsets = int32([ox(:), oy(:), oz(:)]);
    ownBlock = all(offsets >= 0 & offsets <= 1, 2);
    offsets = offsets(~ownBlock, :);
    nOffsets = size(offsets, 1);

    VERIFY_CHUNK = 50000;

    for d = double(unique(depths(candidateIds)))'
        ids = candidateIds(depths(candidateIds) == uint8(d));
        level = d + 1;
        gridRes = int32(2^level);
        nIds = numel(ids);

        for s0 = 1:VERIFY_CHUNK:nIds
            e0 = min(nIds, s0 + VERIFY_CHUNK - 1);
            ijk = int32(gridIJK(ids(s0:e0), :));
            nChunk = size(ijk, 1);

            keys = zeros(nChunk * nOffsets, 1, 'uint64');
            ptr = 0;
            for k = 1:nOffsets
                nbrIJK = 2 * ijk + offsets(k, :);
                valid  = nbrIJK(:, 1) >= 0 & nbrIJK(:, 1) < gridRes & ...
                         nbrIJK(:, 2) >= 0 & nbrIJK(:, 2) < gridRes & ...
                         nbrIJK(:, 3) >= 0 & nbrIJK(:, 3) < gridRes;
                nValid = sum(valid);
                if nValid == 0
                    continue;
                end
                morton = encodeMorton3DVec(nbrIJK(valid, :), level);
                keys(ptr + (1:nValid)) = makeLocationKey(level, morton);
                ptr = ptr + nValid;
            end

            if ptr == 0
                continue;
            end
            keys = unique(keys(1:ptr));
            keys = keys(isKey(hashMap, keys));
            if isempty(keys)
                continue;
            end

            touchingIds = double(hashMap(keys));
            if any(~isLeaf(touchingIds))
                isBalanced = false;
                return;
            end
        end
    end
end

function morton = encodeMorton3DVec(ijk, depth)
%ENCODEMORTON3DVEC Vectorized Morton bit-interleaving for an N-by-3 index matrix.
    n = size(ijk, 1);
    ijkU = uint64(ijk);
    morton = zeros(n, 1, 'uint64');
    for bit = 0:(depth - 1)
        bx = bitand(bitshift(ijkU(:, 1), -bit), uint64(1));
        by = bitand(bitshift(ijkU(:, 2), -bit), uint64(1));
        bz = bitand(bitshift(ijkU(:, 3), -bit), uint64(1));
        morton = bitor(morton, bitshift(bx, 3 * bit));
        morton = bitor(morton, bitshift(by, 3 * bit + 1));
        morton = bitor(morton, bitshift(bz, 3 * bit + 2));
    end
end

%% =========================================================================
%% EXACT INSIDE-OUTSIDE TESTS FOR CLOSED MESHES (RAY PARITY)
%% =========================================================================

function inside = insideTestByRayParity(queryPts, cadData)
%INSIDETESTBYRAYPARITY Exact inside test for a watertight mesh by vertical ray parity.
%
%   Query points are binned in the x-y plane and each triangle is registered in
%   the bins of its x-y bounding box, so each point tests only nearby triangles.
%   A ray along +Z is intersected with those triangles; an odd number of hits
%   above the query point means the point lies inside the closed solid. The test
%   is exact for a closed, consistently oriented mesh and scales to millions of
%   points, unlike winding-number sampling over every triangle.
    nPts = size(queryPts, 1);
    inside = false(nPts, 1);
    if nPts == 0 || cadData.numFaces == 0
        return;
    end

    span   = max(cadData.extents);
    tol    = 1e-9 * max(1.0, span);
    nudge  = 1e-7 * max(1.0, span);
    detTol = 1e-12 * max(1.0, span)^2;

    qx = queryPts(:, 1) + nudge;
    qy = queryPts(:, 2) + 2.0 * nudge;
    qz = queryPts(:, 3);

    xMin = cadData.minCorner(1) - tol;
    yMin = cadData.minCorner(2) - tol;
    xMax = cadData.maxCorner(1) + tol;
    yMax = cadData.maxCorner(2) + tol;
    zMin = cadData.minCorner(3) - tol;
    zMax = cadData.maxCorner(3) + tol;

    candidateIds = find(qx > xMin & qx < xMax & qy > yMin & qy < yMax & ...
                        qz > zMin & qz < zMax);
    if isempty(candidateIds)
        return;
    end

    nBins = max(32, min(256, ceil(sqrt(nPts))));
    dx = (xMax - xMin) / nBins;
    dy = (yMax - yMin) / nBins;

    [triSorted, pixCount, pixStart] = binTrianglesInXY(cadData, xMin, yMin, ...
        dx, dy, nBins, tol);

    v1x = cadData.triangleV1(:, 1);
    v1y = cadData.triangleV1(:, 2);
    v1z = cadData.triangleV1(:, 3);
    e1x = cadData.triangleV2(:, 1) - v1x;
    e1y = cadData.triangleV2(:, 2) - v1y;
    e1z = cadData.triangleV2(:, 3) - v1z;
    e2x = cadData.triangleV3(:, 1) - v1x;
    e2y = cadData.triangleV3(:, 2) - v1y;
    e2z = cadData.triangleV3(:, 3) - v1z;
    detAll = -e1x .* e2y + e1y .* e2x;

    pixX = max(1, min(nBins, floor((qx(candidateIds) - xMin) / dx) + 1));
    pixY = max(1, min(nBins, floor((qy(candidateIds) - yMin) / dy) + 1));
    pixOfPoint = pixX + nBins * (pixY - 1);

    nCand = numel(candidateIds);
    meanTrisPerBin = max(1.0, mean(pixCount(pixOfPoint)));
    chunkPts = max(500, floor(2e6 / meanTrisPerBin));

    for s0 = 1:chunkPts:nCand
        eIdx = min(nCand, s0 + chunkPts - 1);
        ids  = candidateIds(s0:eIdx);
        p    = pixOfPoint(s0:eIdx);
        cnt  = pixCount(p);
        nPairs = sum(cnt);
        if nPairs == 0
            continue;
        end

        repIds    = reshape(repelem(ids, cnt), [], 1);
        positions = reshape(repelem(pixStart(p) + 1, cnt), [], 1) + (0:nPairs - 1)' - ...
                    reshape(repelem(cumsum(cnt) - cnt, cnt), [], 1);
        tri = triSorted(positions);

        ax = qx(repIds) - v1x(tri);
        ay = qy(repIds) - v1y(tri);
        az = qz(repIds) - v1z(tri);

        det = detAll(tri);
        invDet = 1.0 ./ det;
        uPar = (-ax .* e2y(tri) + ay .* e2x(tri)) .* invDet;

        qvx = ay .* e1z(tri) - az .* e1y(tri);
        qvy = az .* e1x(tri) - ax .* e1z(tri);
        qvz = ax .* e1y(tri) - ay .* e1x(tri);
        vPar = qvz .* invDet;

        tVal = (e2x(tri) .* qvx + e2y(tri) .* qvy + e2z(tri) .* qvz) .* invDet;

        isHit = abs(det) > detTol & uPar >= 0 & vPar >= 0 & ...
                (uPar + vPar) <= 1 & tVal > 0;

        hitCount = accumarray(reshape(repelem((1:numel(ids))', cnt), [], 1), double(isHit), ...
            [numel(ids), 1]);
        inside(ids) = mod(hitCount, 2) == 1;
    end
end

function gtGrid = rayColumnOccupancy(cadData, rootBounds, gridRes)
%RAYCOLUMNOCCUPANCY Solid occupancy of a closed mesh on a regular grid by ray parity.
%
%   Delegates to the slab-based rayColumnOccupancySlab helper so peak RAM stays
%   bounded even for high resolutions (512^3 and 1024^3).
    gtGrid = rayColumnOccupancySlab(cadData, rootBounds, gridRes, 1, gridRes);
end

function gtSlab = rayColumnOccupancySlab(cadData, rootBounds, gridRes, yStart, yEnd, maxBytes)
%RAYCOLUMNOCCUPANCYSLAB Vertical ray-parity occupancy for Y-slab [yStart, yEnd].
%
%   Computes exact solid occupancy for columns (x in 1..N, y in yStart..yEnd,
%   z in 1..N). Processes columns in bounded sub-chunks so peak RAM stays
%   strictly within maxBytes even at depth 10 (N = 1024).
    if nargin < 6 || isempty(maxBytes)
        maxBytes = 128e6;
    end

    N = gridRes;
    nY = yEnd - yStart + 1;
    gtSlab = false(N, nY, N);
    if nY <= 0 || cadData.numFaces == 0
        return;
    end

    minCorner = rootBounds(1, :);
    cellSize  = (rootBounds(2, 1) - rootBounds(1, 1)) / N;
    if cellSize <= 0
        return;
    end

    span   = max(cadData.extents);
    tol    = 1e-9 * max(1.0, span);
    nudge  = 1e-7 * max(1.0, span);
    detTol = 1e-12 * max(1.0, span)^2;

    x0 = minCorner(1);
    y0 = minCorner(2);
    z0 = minCorner(3);
    zOrigin = z0 - 1.0;

    v1x = cadData.triangleV1(:, 1);
    v1y = cadData.triangleV1(:, 2);
    v1z = cadData.triangleV1(:, 3);
    e1  = cadData.triangleV2 - cadData.triangleV1;
    e2  = cadData.triangleV3 - cadData.triangleV1;
    detAll = -e1(:, 1) .* e2(:, 2) + e1(:, 2) .* e2(:, 1);

    % Sub-chunk Y rows inside [yStart, yEnd] so accumarray + cumsum fit in maxBytes
    bytesPerRow = max(1, 16 * N * (N + 1));
    subRows = max(1, min(nY, floor(maxBytes / bytesPerRow)));

    for ys = yStart:subRows:yEnd
        ye = min(yEnd, ys + subRows - 1);
        nSubY = ye - ys + 1;
        nSubCols = N * nSubY;

        [triSorted, ~, pixStart] = binTrianglesInXYSlab(cadData, x0, y0, ...
            cellSize, cellSize, N, ys, ye, tol);
        nEntries = double(pixStart(end));
        if nEntries == 0
            continue;
        end

        % Build hit accumarray in bounded pair chunks so giant triangles never spike RAM
        PAIR_CHUNK = 2000000;
        hits = zeros(nSubCols, N + 1);
        pixCounts = diff(pixStart);
        validPix  = find(pixCounts > 0);
        allPixIds = reshape(repelem(uint32(validPix), pixCounts(validPix)), [], 1);

        for p0 = 1:PAIR_CHUNK:nEntries
            p1 = min(nEntries, p0 + PAIR_CHUNK - 1);
            entryPixel = reshape(double(allPixIds(p0:p1)), [], 1);
            tri = reshape(double(triSorted(p0:p1)), [], 1);

            ix = mod(entryPixel - 1, N) + 1;
            iyLocal = floor((entryPixel - 1) / N) + 1;
            iyGlobal = iyLocal + (ys - 1);
            qx0 = x0 + (ix - 0.5) * cellSize + nudge;
            qy0 = y0 + (iyGlobal - 0.5) * cellSize + 2.0 * nudge;

            ax = qx0 - v1x(tri);
            ay = qy0 - v1y(tri);
            az = zOrigin - v1z(tri);

            det = detAll(tri);
            invDet = 1.0 ./ det;
            uPar = (-ax .* e2(tri, 2) + ay .* e2(tri, 1)) .* invDet;

            qvx = ay .* e1(tri, 3) - az .* e1(tri, 2);
            qvy = az .* e1(tri, 1) - ax .* e1(tri, 3);
            qvz = ax .* e1(tri, 2) - ay .* e1(tri, 1);
            vPar = qvz .* invDet;

            tVal = (e2(tri, 1) .* qvx + e2(tri, 2) .* qvy + e2(tri, 3) .* qvz) .* invDet;

            isHit = abs(det) > detTol & uPar >= 0 & vPar >= 0 & ...
                    (uPar + vPar) <= 1 & tVal > 0;
            if ~any(isHit)
                continue;
            end

            zHit   = zOrigin + tVal(isHit);
            pixHit = entryPixel(isHit);
            level  = ceil((zHit - z0) / cellSize + 0.5) - 1;
            level  = max(0, min(N, level));

            hits = hits + accumarray([pixHit, level + 1], 1, [nSubCols, N + 1]);
        end

        hitsAbove = cumsum(hits, 2, 'reverse');
        clear hits;
        insideMat = mod(hitsAbove(:, 2:(N + 1)), 2) == 1;
        clear hitsAbove;

        localRange = (ys - yStart + 1):(ye - yStart + 1);
        gtSlab(:, localRange, :) = permute(reshape(insideMat.', N, N, nSubY), [2, 3, 1]);
        clear insideMat allPixIds triSorted pixStart;
    end
end

function [triSorted, pixCount, pixStart] = binTrianglesInXY(cadData, x0, y0, ...
    dx, dy, nBins, tol)
%BINTRIANGLESINXY Groups triangle indices by the x-y bins of their bounding box.
%   Returns the triangle ids sorted by bin, the triangle count per bin, and the
%   0-based start offset of each bin in the sorted list.
    [triSorted, pixCount, pixStart] = binTrianglesInXYSlab(cadData, x0, y0, ...
        dx, dy, nBins, 1, nBins, tol);
end

function [triSorted, pixCount, pixStart] = binTrianglesInXYSlab(cadData, x0, y0, ...
    dx, dy, nBins, yStart, yEnd, tol)
%BINTRIANGLESINXYSLAB Bins triangles overlapping Y-rows [yStart, yEnd].
%   Uses uint32 indices to halve memory footprint on large meshes and fine grids.
    nY = yEnd - yStart + 1;
    bx0 = max(1, min(nBins, floor((cadData.faceMin(:, 1) - tol - x0) / dx) + 1));
    bx1 = max(1, min(nBins, floor((cadData.faceMax(:, 1) + tol - x0) / dx) + 1));
    by0 = floor((cadData.faceMin(:, 2) - tol - y0) / dy) + 1;
    by1 = floor((cadData.faceMax(:, 2) + tol - y0) / dy) + 1;

    overlapsSlab = (by1 >= yStart) & (by0 <= yEnd);
    activeTriIds = uint32(find(overlapsSlab));
    if isempty(activeTriIds)
        triSorted = zeros(0, 1, 'uint32');
        pixCount  = zeros(nBins * nY, 1);
        pixStart  = zeros(nBins * nY + 1, 1);
        return;
    end

    bx0 = bx0(activeTriIds);
    bx1 = bx1(activeTriIds);
    by0 = max(yStart, by0(activeTriIds)) - yStart + 1;
    by1 = min(yEnd,   by1(activeTriIds)) - yStart + 1;

    counts   = (bx1 - bx0 + 1) .* (by1 - by0 + 1);
    nEntries = sum(counts);
    nActive  = numel(activeTriIds);

    triPos   = reshape(repelem(uint32((1:nActive)'), counts), [], 1);
    localIds = (0:nEntries - 1)' - reshape(repelem(cumsum(counts) - counts, counts), [], 1);
    nxSpan   = bx1(triPos) - bx0(triPos) + 1;
    kx       = mod(localIds, nxSpan);
    ky       = (localIds - kx) ./ nxSpan;
    pixIds   = uint32((bx0(triPos) + kx) + nBins * (by0(triPos) + ky - 1));
    triIds   = activeTriIds(triPos);
    clear triPos localIds nxSpan kx ky;

    [pixSorted, sortOrder] = sort(pixIds);
    clear pixIds;
    triSorted = triIds(sortOrder);
    clear triIds sortOrder;
    pixCount  = accumarray(double(pixSorted), 1, [nBins * nY, 1]);
    pixStart  = cumsum([0; pixCount]);
end

function exportFile = exportMixedCellsForPython(tree, cadData, options)
%EXPORTMIXEDCELLSFORPYTHON Saves boundary (Mixed) leaf cell geometry to a .mat file.
%   The file holds one struct, MIXEDCELLS, with contiguous numeric arrays for
%   downstream surface reconstruction in Python. This function adds no
%   reconstruction logic; it only packages the Mixed leaf data.
%   Note: the v7 writer stores whole-number doubles (depths, gridIJK, maxDepth)
%   as small integers to save space. MATLAB converts them back to double on
%   load; Python readers such as scipy.io.loadmat return the integer type.
%   Cast them with numpy.asarray(..., dtype=float) if doubles are required.

    isMixedLeaf = tree.isLeaf & (tree.states == uint8(tree.stateMixed));
    nCells = nnz(isMixedLeaf);

    centers     = tree.centers(isMixedLeaf, :);
    halfSizes   = tree.halfSizes(isMixedLeaf);
    sizes       = 2.0 * halfSizes;
    normals     = tree.surfaceNormals(isMixedLeaf, :);
    planeD      = tree.planeD(isMixedLeaf);
    depths      = double(tree.depths(isMixedLeaf));
    gridIJK     = double(tree.gridIJK(isMixedLeaf, :));
    mortonCodes = uint64(tree.mortonCodes(isMixedLeaf));

    mixedCells = struct();
    mixedCells.centers     = centers;
    mixedCells.halfSizes   = halfSizes;
    mixedCells.sizes       = sizes;
    mixedCells.normals     = normals;
    mixedCells.planeD      = planeD;
    mixedCells.depths      = depths;
    mixedCells.gridIJK     = gridIJK;
    mixedCells.mortonCodes = mortonCodes;
    mixedCells.rootBounds  = tree.rootBounds;
    mixedCells.rootCenter  = tree.rootCenter;
    mixedCells.rootSize    = tree.rootSize;
    mixedCells.maxDepth    = double(tree.maxDepth);
    mixedCells.modelName   = char(cadData.modelName);

    if nCells == 0 && options.verbose
        fprintf('[Export] Warning: no Mixed leaf cells to export. Saving empty arrays.\n');
    end

    exportFile = char(options.mixedExportPath);
    if isempty(exportFile)
        safeName = regexprep(char(cadData.modelName), '[^A-Za-z0-9_\-]', '_');
        exportFile = fullfile(char(options.outputDir), sprintf('%s_mixed_cells.mat', safeName));
    end
    outFolder = fileparts(exportFile);
    if ~isempty(outFolder) && ~isfolder(outFolder)
        mkdir(outFolder);
    end

    % Use a v7 file for small exports; v7.3 for very large ones (> 2 GB).
    bytesPerCell = 8 * (3 + 1 + 1 + 3 + 1 + 1 + 3 + 1);
    if nCells * bytesPerCell > 2e9
        save(exportFile, 'mixedCells', '-v7.3');
    else
        save(exportFile, 'mixedCells', '-v7');
    end
end

function tree = extractTreeLeaves(tree)
%EXTRACTREELEAVES Updates leaf indices and summary counts on tree struct.
    isLeafMask = tree.isLeaf;
    nodeStates = tree.states;

    emptyLeaves  = find(isLeafMask & (nodeStates == uint8(tree.stateEmpty)));
    filledLeaves = find(isLeafMask & (nodeStates == uint8(tree.stateFilled)));
    mixedLeaves  = find(isLeafMask & (nodeStates == uint8(tree.stateMixed)));

    tree.numLeaves       = nnz(isLeafMask);
    tree.numEmptyLeaves  = numel(emptyLeaves);
    tree.numFilledLeaves = numel(filledLeaves);
    tree.numMixedLeaves  = numel(mixedLeaves);
    tree.emptyLeafIdx    = emptyLeaves(:);
    tree.filledLeafIdx   = filledLeaves(:);
    tree.mixedLeafIdx    = mixedLeaves(:);
end

%% =========================================================================
%% GENERALIZED WINDING NUMBER (JACOBSON ET AL. 2013 / BARILL ET AL. 2018)
%% =========================================================================

function isInside = isPointInsideSolid(queryPts, cadData)
%ISPOINTINSIDESOLID Robust solid interior test for 1 or N query points.
    arguments
        queryPts (:,3) double
        cadData (1,1) struct
    end

    nPts = size(queryPts, 1);
    isInside = false(nPts, 1);
    if nPts == 0
        return;
    end

    aabbTol = 1e-9 * max(1.0, max(cadData.extents));
    inBox = all(queryPts >= (cadData.minCorner - aabbTol), 2) & ...
            all(queryPts <= (cadData.maxCorner + aabbTol), 2);
    if ~any(inBox)
        return;
    end

    ptsSub = queryPts(inBox, :);

    if isfield(cadData, 'volTR') && ~isempty(cadData.volTR)
        ti = pointLocation(cadData.volTR, ptsSub);
        isInside(inBox) = ~isnan(ti);
        return;
    end

    nSub = size(ptsSub, 1);
    nFaces = cadData.numFaces;

    % Closed meshes: exact ray parity is far cheaper than GWN for large batches
    if cadData.isWatertight && nSub > 2048
        isInside(inBox) = insideTestByRayParity(ptsSub, cadData);
        return;
    end

    if (nSub <= 1024) || (nFaces <= 300)
        w = computeGeneralizedWindingNumber(ptsSub, cadData);
    else
        w = computeAcceleratedWindingNumber(ptsSub, cadData);
    end

    if cadData.isWatertight
        isInsideSub = (cadData.orientationSign * w) >= 0.5;
    else
        isInsideSub = abs(w) >= 0.5;
    end
    isInside(inBox) = isInsideSub;
end

function w = computeGeneralizedWindingNumber(queryPts, cadData)
%COMPUTEGENERALIZEDWINDINGNUMBER Exact Van Oosterom-Strackee solid angle GWN.
    arguments
        queryPts (:,3) double
        cadData (1,1) struct
    end

    nPts   = size(queryPts, 1);
    nFaces = cadData.numFaces;
    w      = zeros(nPts, 1);

    if nPts == 0 || nFaces == 0
        return;
    end

    v1 = cadData.triangleV1;
    v2 = cadData.triangleV2;
    v3 = cadData.triangleV3;

    ptsPerChunk = max(1, min(nPts, floor(1000000 / max(1, nFaces))));

    for startIdx = 1:ptsPerChunk:nPts
        endIdx = min(nPts, startIdx + ptsPerChunk - 1);
        q = queryPts(startIdx:endIdx, :);
        m = size(q, 1);

        ax = v1(:, 1)' - q(:, 1);
        ay = v1(:, 2)' - q(:, 2);
        az = v1(:, 3)' - q(:, 3);

        bx = v2(:, 1)' - q(:, 1);
        by = v2(:, 2)' - q(:, 2);
        bz = v2(:, 3)' - q(:, 3);

        cx = v3(:, 1)' - q(:, 1);
        cy = v3(:, 2)' - q(:, 2);
        cz = v3(:, 3)' - q(:, 3);

        na = sqrt(ax.^2 + ay.^2 + az.^2);
        nb = sqrt(bx.^2 + by.^2 + bz.^2);
        nc = sqrt(cx.^2 + cy.^2 + cz.^2);

        bxcX = by .* cz - bz .* cy;
        bxcY = bz .* cx - bx .* cz;
        bxcZ = bx .* cy - by .* cx;
        detABC = ax .* bxcX + ay .* bxcY + az .* bxcZ;

        ab = ax .* bx + ay .* by + az .* bz;
        bc = bx .* cx + by .* cy + bz .* cz;
        ca = cx .* ax + cy .* ay + cz .* az;

        denom = na .* nb .* nc + ab .* nc + bc .* na + ca .* nb;

        solidAngles = 2.0 * atan2(detABC, denom);
        isDegenerate = (na < 1e-14) | (nb < 1e-14) | (nc < 1e-14);
        if any(isDegenerate, 'all')
            solidAngles(isDegenerate) = 0.0;
        end

        w(startIdx:endIdx) = reshape(sum(solidAngles, 2) / (4.0 * pi), m, 1);
    end
end

function w = computeAcceleratedWindingNumber(queryPts, cadData)
%COMPUTEACCELERATEDWINDINGNUMBER Conservative MAC dipole GWN with exact band fallback.
%
%   Uses a 12x12x12 spatial cluster grid with conservative Multipole Acceptance
%   Criterion farRatio = 8.0 (d > 8 * R_cluster, ensuring dipole error < 1e-3),
%   and re-evaluates any points in [0.15, 0.85] with exact Van Oosterom-Strackee GWN.
    nPts = size(queryPts, 1);
    w = zeros(nPts, 1);

    centroids = (cadData.triangleV1 + cadData.triangleV2 + cadData.triangleV3) / 3.0;
    span = max(cadData.extents, 1e-9);
    gridN = 12;
    cellIdx = floor(((centroids - cadData.minCorner) ./ span) * gridN);
    cellIdx = max(0, min(gridN - 1, cellIdx));
    flatCell = cellIdx(:, 1) + gridN * cellIdx(:, 2) + (gridN^2) * cellIdx(:, 3) + 1;

    [uniqueCells, ~, groupId] = unique(flatCell);
    nClusters = numel(uniqueCells);

    clusterCenter  = zeros(nClusters, 3);
    clusterRadius  = zeros(nClusters, 1);
    clusterVecArea = zeros(nClusters, 3);
    clusterTris    = cell(nClusters, 1);

    for k = 1:nClusters
        triIds = find(groupId == k);
        clusterTris{k} = triIds;

        areas = cadData.faceAreas(triIds);
        totalArea = sum(areas);
        if totalArea > 0
            cPt = sum(centroids(triIds, :) .* areas, 1) / totalArea;
        else
            cPt = mean(centroids(triIds, :), 1);
        end
        clusterCenter(k, :) = cPt;
        clusterVecArea(k, :) = sum(cadData.faceNormals(triIds, :) .* areas, 1);

        ptsCluster = [cadData.triangleV1(triIds, :); ...
                      cadData.triangleV2(triIds, :); ...
                      cadData.triangleV3(triIds, :)];
        clusterRadius(k) = max(vecnorm(ptsCluster - cPt, 2, 2));
    end

    % Conservative Multipole Acceptance Criterion (MAC: d > 8 * R_cluster)
    farRatio = 8.0;
    chunkSize = 1024;
    v1All = cadData.triangleV1;
    v2All = cadData.triangleV2;
    v3All = cadData.triangleV3;

    for sIdx = 1:chunkSize:nPts
        eIdx = min(nPts, sIdx + chunkSize - 1);
        q = queryPts(sIdx:eIdx, :);
        m = size(q, 1);
        wChunk = zeros(m, 1);

        for k = 1:nClusters
            diffVec = clusterCenter(k, :) - q;
            distSq = sum(diffVec.^2, 2);
            threshSq = (farRatio * clusterRadius(k))^2;
            isFar = distSq > threshSq;

            if any(isFar)
                d3 = distSq(isFar) .* sqrt(distSq(isFar));
                d3(d3 < 1e-24) = 1e-24;
                dipole = sum(diffVec(isFar, :) .* clusterVecArea(k, :), 2) ./ (4.0 * pi * d3);
                wChunk(isFar) = wChunk(isFar) + dipole;
            end

            if any(~isFar)
                qNear = q(~isFar, :);
                triIds = clusterTris{k};
                subCad = struct('triangleV1', v1All(triIds, :), ...
                                'triangleV2', v2All(triIds, :), ...
                                'triangleV3', v3All(triIds, :), ...
                                'numFaces', numel(triIds));
                wChunk(~isFar) = wChunk(~isFar) + computeGeneralizedWindingNumber(qNear, subCad);
            end
        end

        w(sIdx:eIdx) = wChunk;
    end

    % Exact GWN verification for any point in a wide band around the 0.5 threshold
    ambigMask = (abs(w) >= 0.15) & (abs(w) <= 0.85);
    if any(ambigMask)
        w(ambigMask) = computeGeneralizedWindingNumber(queryPts(ambigMask, :), cadData);
    end
end

%% =========================================================================
%% SCIENTIFIC VALIDATION METRICS & BOUNDARY-SURFACE DISTANCES
%% =========================================================================

function metrics = computeValidationMetrics(tree, cadData, targetDepth, options)
%COMPUTEVALIDATIONMETRICS Evaluates IoU, Dice, Boundary-Surface Point-to-Triangle
%   Chamfer/Hausdorff distances, and genuine per-depth convergence data.
%   Automatically switches to Y-slab streaming when N >= 512 (depths 9-10) so
%   dense N^3 grids (1 GB+ at N=1024) are never allocated in full.
    if islogical(options)
        verboseFlag    = options;
        streamMemoryMB = 128;
    else
        verboseFlag    = options.verbose;
        streamMemoryMB = options.streamMemoryMB;
    end
    streamBytes = double(streamMemoryMB) * 1e6;

    N = 2^targetDepth;

    % 1 & 2. Evaluate confusion metrics + boundary surface distances
    tStage = tic;
    [iou, dice, precision, recall, tp, fp, fn, tn, chamferDistance, hausdorffDist] = ...
        evaluateDepthValidation(tree, cadData, targetDepth, streamBytes, verboseFlag);
    if verboseFlag
        fprintf('[Validate] Depth %d (%d^3 = %d cells) IoU/Dice + Chamfer/Hausdorff in %.2f s\n', ...
            targetDepth, N, N^3, toc(tStage));
    end

    % 3. Leaf Count Reduction vs Dense N^3 Grid
    denseVoxelCount  = N^3;
    octreeNodeCount  = tree.numNodes;
    octreeLeafCount  = tree.numLeaves;
    compressionRatio = (1.0 - (octreeLeafCount / denseVoxelCount)) * 100.0;

    % 4. Genuine Multi-Depth Hierarchical Evolution (Depth 1 to targetDepth)
    depthLevels = (1:targetDepth)';
    depthIou    = zeros(targetDepth, 1);
    depthDice   = zeros(targetDepth, 1);
    depthNodes  = zeros(targetDepth, 1);
    depthDense  = (2.^depthLevels).^3;
    depthError  = zeros(targetDepth, 1);

    allDepths = double(tree.depths);
    for d = 1:targetDepth
        depthNodes(d) = sum(allDepths <= d);

        if d == targetDepth
            depthIou(d)   = iou;
            depthDice(d)  = dice;
            depthError(d) = chamferDistance;
        else
            [depthIou(d), depthDice(d), ~, ~, ~, ~, ~, ~, depthError(d)] = ...
                evaluateDepthValidation(tree, cadData, d, streamBytes, false);
        end
    end

    metrics = struct();
    metrics.iou                 = iou;
    metrics.dice                = dice;
    metrics.precision           = precision;
    metrics.recall              = recall;
    metrics.truePositives       = tp;
    metrics.falsePositives      = fp;
    metrics.falseNegatives      = fn;
    metrics.trueNegatives       = tn;
    metrics.chamferDistance     = chamferDistance;
    metrics.hausdorffDist       = hausdorffDist;
    metrics.compressionRatio    = compressionRatio;
    metrics.denseVoxelCount     = denseVoxelCount;
    metrics.octreeNodeCount     = octreeNodeCount;
    metrics.octreeLeafCount     = octreeLeafCount;
    metrics.gridResolution      = N;
    metrics.vsoSurfaceLeafCount = numel(tree.mixedLeafIdx);
    metrics.isBalanced2to1      = tree.isBalanced2to1;

    metrics.depthEvolution = struct(...
        'depths', depthLevels, ...
        'iou', depthIou, ...
        'dice', depthDice, ...
        'numNodes', depthNodes, ...
        'denseEquivalent', depthDense, ...
        'chamferError', depthError);
end

function [iou, dice, precision, recall, tp, fp, fn, tn, chamferDist, hausdorffDist] = ...
    evaluateDepthValidation(tree, cadData, depthLevel, streamBytes, verboseFlag)
%EVALUATEDEPTHVALIDATION Computes exact overlap and surface distances at depthLevel.
%   Uses direct in-memory grids for N < 512 and Y-slab streaming for N >= 512
%   (or whenever N^3 exceeds streamBytes / 2).
    N = 2^depthLevel;
    rootBounds = tree.rootBounds;
    useStreaming = (N >= 512) || (double(N)^3 > 0.5 * streamBytes);

    if ~useStreaming
        octGrid = evaluateOctreeOccupancyAtDepth(tree, depthLevel);
        gtGrid  = computeGroundTruthGrid(cadData, rootBounds, N);
        [iou, dice, precision, recall, tp, fp, fn, tn] = computeConfusionMetrics(octGrid, gtGrid);
        [chamferDist, hausdorffDist] = computeBidirectionalSurfaceDistances( ...
            octGrid, rootBounds, cadData);
        return;
    end

    [tp, fp, fn, tn, octBndMesh] = computeStreamingConfusionAndBoundary( ...
        tree, cadData, depthLevel, streamBytes, verboseFlag);
    [iou, dice, precision, recall] = finalizeConfusionMetrics(tp, fp, fn, tn);
    [chamferDist, hausdorffDist] = computeSurfaceDistancesFromBoundaryMesh(octBndMesh, cadData);
end

function [tp, fp, fn, tn, bndMesh] = computeStreamingConfusionAndBoundary( ...
    tree, cadData, depthLevel, streamBytes, verboseFlag)
%COMPUTESTREAMINGCONFUSIONANDBOUNDARY Single-pass Y-slab confusion & boundary extraction.
%   Computes exact (tp, fp, fn, tn) and the exact welded exposed boundary mesh
%   without ever allocating a dense N^3 logical volume (1 GB at N=1024).
    N = 2^depthLevel;
    rootBounds = tree.rootBounds;

    % Pre-extract solid nodes active at depthLevel and their global grid ranges
    activeMask = (tree.depths == uint8(depthLevel)) | ...
                 (tree.isLeaf & (tree.depths < uint8(depthLevel)));
    solidMask  = activeMask & ...
                 ((tree.states == uint8(tree.stateFilled)) | ...
                  (tree.states == uint8(tree.stateMixed)));
    solidIds   = find(solidMask);

    spans   = bitshift(int32(1), depthLevel - double(tree.depths(solidIds)));
    ijkBase = int32(tree.gridIJK(solidIds, :));
    xMinAll = ijkBase(:, 1) .* spans + 1;
    xMaxAll = xMinAll + spans - 1;
    yMinAll = ijkBase(:, 2) .* spans + 1;
    yMaxAll = yMinAll + spans - 1;
    zMinAll = ijkBase(:, 3) .* spans + 1;
    zMaxAll = zMinAll + spans - 1;
    clear solidIds spans ijkBase;

    % Size Y-slabs to keep octSlab + halo + gtSlab well inside streamBytes
    bytesPerRow = max(1, 3 * double(N) * double(N));
    slabRows    = max(1, min(N, floor((0.5 * streamBytes) / bytesPerRow)));
    nSlabs      = ceil(N / slabRows);
    slabQuads   = cell(nSlabs, 1);

    tp = 0.0;
    fp = 0.0;
    fn = 0.0;
    tn = 0.0;
    tStreamStart = tic;

    for sIdx = 1:nSlabs
        yStart = (sIdx - 1) * slabRows + 1;
        yEnd   = min(N, yStart + slabRows - 1);
        hasMinusHalo = (yStart > 1);
        hasPlusHalo  = (yEnd < N);
        yHaloStart   = yStart - double(hasMinusHalo);
        yHaloEnd     = yEnd + double(hasPlusHalo);
        nHaloY       = yHaloEnd - yHaloStart + 1;

        octSlab = false(N, nHaloY, N);
        hitNode = find((yMaxAll >= yHaloStart) & (yMinAll <= yHaloEnd));
        for k = 1:numel(hitNode)
            idx = hitNode(k);
            yl0 = max(yMinAll(idx), yHaloStart) - yHaloStart + 1;
            yl1 = min(yMaxAll(idx), yHaloEnd)   - yHaloStart + 1;
            octSlab(xMinAll(idx):xMaxAll(idx), yl0:yl1, zMinAll(idx):zMaxAll(idx)) = true;
        end

        intStart = 1 + double(hasMinusHalo);
        intEnd   = intStart + (yEnd - yStart);
        coreOct  = octSlab(:, intStart:intEnd, :);

        if cadData.isWatertight && cadData.numFaces > 0
            gtSlab = rayColumnOccupancySlab(cadData, rootBounds, N, yStart, yEnd, 0.75 * streamBytes);
        else
            gtSlab = computeGroundTruthSlabGWN(cadData, rootBounds, N, yStart, yEnd);
        end

        tp = tp + nnz(coreOct & gtSlab);
        fp = fp + nnz(coreOct & ~gtSlab);
        fn = fn + nnz(~coreOct & gtSlab);
        tn = tn + nnz(~coreOct & ~gtSlab);
        clear gtSlab coreOct;

        slabQuads{sIdx} = extractSlabBoundaryQuads(octSlab, N, yStart, yEnd, ...
            hasMinusHalo, hasPlusHalo);
        clear octSlab;

        if verboseFlag && (sIdx == 1 || sIdx == nSlabs || mod(sIdx, max(1, floor(nSlabs / 8))) == 0)
            elapsed = toc(tStreamStart);
            eta = elapsed * (nSlabs - sIdx) / max(1, sIdx);
            fprintf('[Validate]   Depth %d slab %d/%d (%.1f s elapsed, ETA %.1f s)\n', ...
                depthLevel, sIdx, nSlabs, elapsed, eta);
        end
    end

    allQuads = vertcat(slabQuads{:});
    clear slabQuads;
    bndMesh = finalizeBoundaryMeshFromQuads(allQuads, N, rootBounds, true);
end

function octGrid = evaluateOctreeOccupancyAtDepth(tree, depthLevel)
%EVALUATEOCTREEOCCUPANCYATDEPTH Reconstructs binary solid occupancy at depthLevel.
    nRes = 2^depthLevel;
    octGrid = false(nRes, nRes, nRes);

    activeMask = (tree.depths == uint8(depthLevel)) | ...
                 (tree.isLeaf & (tree.depths < uint8(depthLevel)));
    solidMask  = activeMask & ...
                 ((tree.states == uint8(tree.stateFilled)) | ...
                  (tree.states == uint8(tree.stateMixed)));
    solidIds   = find(solidMask);

    spans   = bitshift(int32(1), depthLevel - double(tree.depths(solidIds)));
    ijkBase = int32(tree.gridIJK(solidIds, :));
    ijkMin  = ijkBase .* spans + 1;
    ijkMax  = ijkMin + spans - 1;

    for idx = 1:numel(solidIds)
        octGrid(ijkMin(idx, 1):ijkMax(idx, 1), ...
                ijkMin(idx, 2):ijkMax(idx, 2), ...
                ijkMin(idx, 3):ijkMax(idx, 3)) = true;
    end
end

function gtGrid = computeGroundTruthGrid(cadData, rootBounds, gridRes)
%COMPUTEGROUNDTRUTHGRID Evaluates ground-truth CAD solid occupancy at resolution gridRes^3.
%   Closed (watertight) meshes use exact vertical ray parity in bounded slabs.
%   Open meshes fall back to bounded-block GWN sampling.
    if cadData.isWatertight && cadData.numFaces > 0
        gtGrid = rayColumnOccupancy(cadData, rootBounds, gridRes);
        return;
    end
    gtGrid = computeGroundTruthSlabGWN(cadData, rootBounds, gridRes, 1, gridRes);
end

function gtSlab = computeGroundTruthSlabGWN(cadData, rootBounds, gridRes, yStart, yEnd)
%COMPUTEGROUNDTRUTHSLABGWN Evaluates non-watertight GWN ground truth on Y-slab [yStart, yEnd].
    nY = yEnd - yStart + 1;
    minCorner = rootBounds(1, :);
    cellSize  = (rootBounds(2, 1) - rootBounds(1, 1)) / gridRes;
    axisX = minCorner(1) + ((1:gridRes)' - 0.5) * cellSize;
    axisY = minCorner(2) + ((yStart:yEnd)' - 0.5) * cellSize;
    axisZ = minCorner(3) + ((1:gridRes)' - 0.5) * cellSize;

    % Block size: the exact GWN path scales with numFaces, so shrink it there.
    if cadData.numFaces <= 300
        blockPts = max(1024, min(262144, floor(2e6 / max(1, cadData.numFaces))));
    else
        blockPts = 1000000;
    end

    totalPts = gridRes * nY * gridRes;
    gtLinear = false(totalPts, 1);

    for startIdx = 1:blockPts:totalPts
        ids = (startIdx:min(totalPts, startIdx + blockPts - 1))';
        [ix, iy, iz] = ind2sub([gridRes, nY, gridRes], ids);
        samplePts = [axisX(ix), axisY(iy), axisZ(iz)];
        gtLinear(ids) = isPointInsideSolid(samplePts, cadData);
    end

    gtSlab = reshape(gtLinear, gridRes, nY, gridRes);
end

function [iou, dice, precision, recall, tp, fp, fn, tn] = computeConfusionMetrics(octGrid, gtGrid)
%COMPUTECONFUSIONMETRICS Computes volumetric overlap metrics between two binary grids.
    tp = double(nnz(octGrid & gtGrid));
    fp = double(nnz(octGrid & ~gtGrid));
    fn = double(nnz(~octGrid & gtGrid));
    tn = double(nnz(~octGrid & ~gtGrid));
    [iou, dice, precision, recall] = finalizeConfusionMetrics(tp, fp, fn, tn);
end

function [iou, dice, precision, recall] = finalizeConfusionMetrics(tp, fp, fn, tn)
%FINALIZECONFUSIONMETRICS Derives IoU, Dice, precision, and recall from counts.
    unionCount = tp + fp + fn;
    if unionCount == 0
        iou = 1.0;
        dice = 1.0;
        precision = 1.0;
        recall = 1.0;
    else
        iou       = tp / unionCount;
        dice      = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn);
        precision = tp / max(1.0, tp + fp);
        recall    = tp / max(1.0, tp + fn);
    end
    % Silence unused tn warning while preserving the canonical 4-count signature
    if tn < 0
        error('octree:InvalidConfusionCount', 'Negative confusion matrix count encountered.');
    end
end

function [chamferDist, hausdorffDist] = computeBidirectionalSurfaceDistances( ...
    octGrid, rootBounds, cadData)
%COMPUTEBIDIRECTIONALSURFACEDISTANCES True Surface-to-Surface Chamfer & Hausdorff (mm).
    octBndMesh = extractOctreeBoundaryMesh(octGrid, rootBounds);
    [chamferDist, hausdorffDist] = computeSurfaceDistancesFromBoundaryMesh(octBndMesh, cadData);
end

function [chamferDist, hausdorffDist] = computeSurfaceDistancesFromBoundaryMesh(octBndMesh, cadData)
%COMPUTESURFACEDISTANCESFROMBOUNDARYMESH Bidirectional Point-to-Triangle distances (mm).
    if octBndMesh.numFaces == 0
        chamferDist = NaN;
        hausdorffDist = NaN;
        return;
    end

    nOctSamples = max(2000, min(8000, 2 * octBndMesh.numFaces));
    nCadSamples = max(2000, min(8000, 4 * cadData.numFaces));

    octSurfPts = sampleMeshSurfaceUniform(octBndMesh, nOctSamples, false);
    cadSurfPts = sampleMeshSurfaceUniform(cadData, nCadSamples, true);

    % Forward: Octree boundary faces -> CAD surface triangles
    distOctToCad = pointToTriangleDistancesExact(octSurfPts, cadData);

    % Backward: CAD surface triangles -> Octree boundary face triangles
    distCadToOct = pointToTriangleDistancesExact(cadSurfPts, octBndMesh);

    chamferDist   = 0.5 * (mean(distOctToCad) + mean(distCadToOct));
    hausdorffDist = max(max(distOctToCad), max(distCadToOct));
end

function bndMesh = extractOctreeBoundaryMesh(octGrid, rootBounds)
%EXTRACTOCTREEBOUNDARYMESH Extracts exposed boundary quads of solid octree occupancy
%   as a welded triangular surface mesh (zero cell-center quantization offset).
    N = size(octGrid, 1);
    quads = extractSlabBoundaryQuads(octGrid, N, 1, N, false, false);
    useCompact = (N >= 512);
    bndMesh = finalizeBoundaryMeshFromQuads(quads, N, rootBounds, useCompact);
end

function quads = extractSlabBoundaryQuads(octSlab, N, yStart, yEnd, hasMinusHalo, hasPlusHalo)
%EXTRACTSLABBOUNDARYQUADS Extracts exposed voxel boundary quads for Y-slab [yStart, yEnd].
%   Processes one face orientation at a time to keep peak memory at 1/6 of the
%   naive 6-mask implementation, and stores global lattice IDs as uint32.
    nY = yEnd - yStart + 1;
    intStart = 1 + double(hasMinusHalo);
    intEnd   = intStart + nY - 1;
    core     = octSlab(:, intStart:intEnd, :);

    if ~any(core, 'all')
        quads = zeros(0, 4, 'uint32');
        return;
    end

    strideY = uint32(N + 1);
    strideZ = uint32((N + 1)^2);
    yOff    = uint32(yStart - 1);
    quadCells = cell(6, 1);

    % +X
    mask = core & ~cat(1, core(2:end, :, :), false(1, nY, N));
    [ix, iy, iz] = ind2sub([N, nY, N], find(mask));
    if ~isempty(ix)
        ux = uint32(ix); uy = uint32(iy) + yOff; uz = uint32(iz);
        quadCells{1} = [ ...
            gridVertIdU32(ux, uy - 1, uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux, uy,     uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux, uy,     uz,     strideY, strideZ), ...
            gridVertIdU32(ux, uy - 1, uz,     strideY, strideZ)];
    end

    % -X
    mask = core & ~cat(1, false(1, nY, N), core(1:(end - 1), :, :));
    [ix, iy, iz] = ind2sub([N, nY, N], find(mask));
    if ~isempty(ix)
        ux = uint32(ix); uy = uint32(iy) + yOff; uz = uint32(iz);
        quadCells{2} = [ ...
            gridVertIdU32(ux - 1, uy - 1, uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy - 1, uz,     strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy,     uz,     strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy,     uz - 1, strideY, strideZ)];
    end

    % +Y (uses upper halo row when available)
    if hasPlusHalo
        yPlusNbr = octSlab(:, (intStart + 1):(intEnd + 1), :);
    else
        yPlusNbr = cat(2, core(:, 2:end, :), false(N, 1, N));
    end
    mask = core & ~yPlusNbr;
    clear yPlusNbr;
    [ix, iy, iz] = ind2sub([N, nY, N], find(mask));
    if ~isempty(ix)
        ux = uint32(ix); uy = uint32(iy) + yOff; uz = uint32(iz);
        quadCells{3} = [ ...
            gridVertIdU32(ux - 1, uy, uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy, uz,     strideY, strideZ), ...
            gridVertIdU32(ux,     uy, uz,     strideY, strideZ), ...
            gridVertIdU32(ux,     uy, uz - 1, strideY, strideZ)];
    end

    % -Y (uses lower halo row when available)
    if hasMinusHalo
        yMinusNbr = octSlab(:, (intStart - 1):(intEnd - 1), :);
    else
        yMinusNbr = cat(2, false(N, 1, N), core(:, 1:(end - 1), :));
    end
    mask = core & ~yMinusNbr;
    clear yMinusNbr;
    [ix, iy, iz] = ind2sub([N, nY, N], find(mask));
    if ~isempty(ix)
        ux = uint32(ix); uy = uint32(iy) + yOff; uz = uint32(iz);
        quadCells{4} = [ ...
            gridVertIdU32(ux - 1, uy - 1, uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux,     uy - 1, uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux,     uy - 1, uz,     strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy - 1, uz,     strideY, strideZ)];
    end

    % +Z
    mask = core & ~cat(3, core(:, :, 2:end), false(N, nY, 1));
    [ix, iy, iz] = ind2sub([N, nY, N], find(mask));
    if ~isempty(ix)
        ux = uint32(ix); uy = uint32(iy) + yOff; uz = uint32(iz);
        quadCells{5} = [ ...
            gridVertIdU32(ux - 1, uy - 1, uz, strideY, strideZ), ...
            gridVertIdU32(ux,     uy - 1, uz, strideY, strideZ), ...
            gridVertIdU32(ux,     uy,     uz, strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy,     uz, strideY, strideZ)];
    end

    % -Z
    mask = core & ~cat(3, false(N, nY, 1), core(:, :, 1:(end - 1)));
    clear core;
    [ix, iy, iz] = ind2sub([N, nY, N], find(mask));
    clear mask;
    if ~isempty(ix)
        ux = uint32(ix); uy = uint32(iy) + yOff; uz = uint32(iz);
        quadCells{6} = [ ...
            gridVertIdU32(ux - 1, uy - 1, uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux - 1, uy,     uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux,     uy,     uz - 1, strideY, strideZ), ...
            gridVertIdU32(ux,     uy - 1, uz - 1, strideY, strideZ)];
    end

    quads = vertcat(quadCells{:});
    if isempty(quads)
        quads = zeros(0, 4, 'uint32');
    end
end

function bndMesh = finalizeBoundaryMeshFromQuads(quads, N, rootBounds, useCompact)
%FINALIZEBOUNDARYMESHFROMQUADS Welds shared vertices and triangulates boundary quads.
%   When useCompact is true (high depths), avoids duplicating triangleV1/V2/V3,
%   faceMin/faceMax, and faceAreas (~1.2 GB savings at depth 10).
    nQuads = size(quads, 1);
    if nQuads == 0
        bndMesh = struct('vertices', zeros(0, 3), 'faces', zeros(0, 3, 'uint32'), ...
            'triangleV1', zeros(0, 3), 'triangleV2', zeros(0, 3), ...
            'triangleV3', zeros(0, 3), 'faceMin', zeros(0, 3), ...
            'faceMax', zeros(0, 3), 'faceAreas', zeros(0, 1), ...
            'isUniformArea', true, 'uniformFaceArea', 0.0, 'numFaces', 0);
        return;
    end

    minCorner = rootBounds(1, :);
    cellSize  = (rootBounds(2, 1) - rootBounds(1, 1)) / N;
    strideY   = N + 1;
    strideZ   = (N + 1)^2;

    [usedGridIds, ~, quadMapped] = unique(quads(:));
    clear quads;
    quadsLocal = reshape(uint32(quadMapped), nQuads, 4);
    clear quadMapped;

    zeroBased = double(usedGridIds) - 1.0;
    clear usedGridIds;
    vz   = floor(zeroBased / strideZ);
    remZ = zeroBased - vz * strideZ;
    vy   = floor(remZ / strideY);
    vx   = remZ - vy * strideY;

    verts = [minCorner(1) + vx * cellSize, ...
             minCorner(2) + vy * cellSize, ...
             minCorner(3) + vz * cellSize];
    clear zeroBased vx vy vz remZ;

    faces = [quadsLocal(:, [1, 2, 3]); quadsLocal(:, [1, 3, 4])];
    clear quadsLocal;

    bndMesh = struct();
    bndMesh.vertices        = verts;
    bndMesh.faces           = faces;
    bndMesh.isUniformArea   = true;
    bndMesh.uniformFaceArea = 0.5 * cellSize^2;
    bndMesh.numFaces        = size(faces, 1);

    if ~useCompact
        v1 = verts(faces(:, 1), :);
        v2 = verts(faces(:, 2), :);
        v3 = verts(faces(:, 3), :);
        bndMesh.triangleV1 = v1;
        bndMesh.triangleV2 = v2;
        bndMesh.triangleV3 = v3;
        bndMesh.faceMin    = min(min(v1, v2), v3);
        bndMesh.faceMax    = max(max(v1, v2), v3);
        bndMesh.faceAreas  = repmat(bndMesh.uniformFaceArea, bndMesh.numFaces, 1);
    end
end

function vid = gridVertIdU32(vx, vy, vz, strideY, strideZ)
%GRIDVERTIDU32 Linear 1-based uint32 vertex index in (N+1)^3 lattice (supports N <= 1624).
    vid = uint32(1) + vx + vy * strideY + vz * strideZ;
end

function dists = pointToTriangleDistancesExact(queryPts, meshData)
%POINTTOTRIANGLEDISTANCESEXACT Exact shortest Euclidean distance from points to triangles.
%   Uses a flat, cell-free bounding-volume hierarchy (int32 index ranges into a
%   single triOrder permutation) so millions of boundary triangles at depth 10
%   require ~100 MB instead of multi-GB cell arrays.
    nPts = size(queryPts, 1);
    dists = zeros(nPts, 1);
    if nPts == 0 || meshData.numFaces == 0
        return;
    end

    if exist('knnsearch', 'file') == 2 && license('test', 'Statistics_Toolbox')
        [~, upperDist] = knnsearch(meshData.vertices, queryPts);
        bestSq = (upperDist + 1e-12).^2;
    else
        % Base MATLAB fallback (no Statistics and Machine Learning Toolbox):
        % Seed BVH pruning using chunked squared distance to a vertex subset.
        nVerts = size(meshData.vertices, 1);
        stride = max(1, floor(nVerts / 512));
        sampleV = meshData.vertices(1:stride:nVerts, :);
        bestSq = inf(nPts, 1);
        chunk = max(1, min(nPts, 1024));
        for sIdx = 1:chunk:nPts
            eIdx = min(nPts, sIdx + chunk - 1);
            qSub = queryPts(sIdx:eIdx, :);
            d2 = (qSub(:, 1) - sampleV(:, 1)').^2 + ...
                 (qSub(:, 2) - sampleV(:, 2)').^2 + ...
                 (qSub(:, 3) - sampleV(:, 3)').^2;
            bestSq(sIdx:eIdx) = (sqrt(min(d2, [], 2)) + 1e-12).^2;
        end
    end

    hasPrecomputed = isfield(meshData, 'triangleV1') && ~isempty(meshData.triangleV1);
    if hasPrecomputed
        v1All = meshData.triangleV1;
        v2All = meshData.triangleV2;
        v3All = meshData.triangleV3;
        fMin  = meshData.faceMin;
        fMax  = meshData.faceMax;
    else
        vertsAll = meshData.vertices;
        facesAll = meshData.faces;
        v1Tmp = vertsAll(facesAll(:, 1), :);
        v2Tmp = vertsAll(facesAll(:, 2), :);
        v3Tmp = vertsAll(facesAll(:, 3), :);
        fMin  = min(min(v1Tmp, v2Tmp), v3Tmp);
        fMax  = max(max(v1Tmp, v2Tmp), v3Tmp);
        clear v1Tmp v2Tmp v3Tmp;
    end

    [nodeMin, nodeMax, nodeLeft, nodeRight, nodeStart, nodeCount, triOrder] = ...
        buildTriangleBVH(fMin, fMax, 16);
    clear fMin fMax;

    stack = zeros(256, 1, 'int32');

    for i = 1:nPts
        p = queryPts(i, :);
        sp = 1;
        stack(1) = int32(1);

        while sp > 0
            nodeId = stack(sp);
            sp = sp - 1;

            if boxDistanceSq(p, nodeMin(nodeId, :), nodeMax(nodeId, :)) >= bestSq(i)
                continue;
            end

            leftId = nodeLeft(nodeId);
            if leftId == 0
                s0   = nodeStart(nodeId);
                tris = triOrder(s0:(s0 + nodeCount(nodeId) - 1));
                if hasPrecomputed
                    sqDist = pointToTrianglesSqDist(p, v1All(tris, :), ...
                        v2All(tris, :), v3All(tris, :));
                else
                    fSub = facesAll(tris, :);
                    sqDist = pointToTrianglesSqDist(p, vertsAll(fSub(:, 1), :), ...
                        vertsAll(fSub(:, 2), :), vertsAll(fSub(:, 3), :));
                end
                bestSq(i) = min(bestSq(i), min(sqDist));
            else
                rightId = nodeRight(nodeId);
                distLeft  = boxDistanceSq(p, nodeMin(leftId, :),  nodeMax(leftId, :));
                distRight = boxDistanceSq(p, nodeMin(rightId, :), nodeMax(rightId, :));

                if sp + 2 > numel(stack)
                    stack = [stack; zeros(numel(stack), 1, 'int32')]; %#ok<AGROW> % Bounded depth growth
                end

                % Push the farther child first so the nearer one is visited first
                if distLeft <= distRight
                    stack(sp + 1) = rightId;
                    stack(sp + 2) = leftId;
                else
                    stack(sp + 1) = leftId;
                    stack(sp + 2) = rightId;
                end
                sp = sp + 2;
            end
        end

        dists(i) = sqrt(max(0.0, bestSq(i)));
    end
end

function d2 = boxDistanceSq(p, bMin, bMax)
%BOXDISTANCESQ Squared distance from a point to an axis-aligned box.
    dx = max(0.0, max(bMin(1) - p(1), p(1) - bMax(1)));
    dy = max(0.0, max(bMin(2) - p(2), p(2) - bMax(2)));
    dz = max(0.0, max(bMin(3) - p(3), p(3) - bMax(3)));
    d2 = dx * dx + dy * dy + dz * dz;
end

function [nodeMin, nodeMax, nodeLeft, nodeRight, nodeStart, nodeCount, triOrder] = ...
    buildTriangleBVH(faceMin, faceMax, maxLeafTris)
%BUILDTRIANGLEBVH Flat, cell-free median-split BVH over triangle bounding boxes.
%   Stores leaf triangle sets as contiguous (nodeStart, nodeCount) ranges into
%   a single int32 permutation array triOrder (O(nFaces / maxLeafTris) nodes).
    nFaces = size(faceMin, 1);
    estNodes = max(16, 2 * ceil(nFaces / max(1, floor(maxLeafTris / 2))) + 16);
    nodeMin   = zeros(estNodes, 3, 'double');
    nodeMax   = zeros(estNodes, 3, 'double');
    nodeLeft  = zeros(estNodes, 1, 'int32');
    nodeRight = zeros(estNodes, 1, 'int32');
    nodeStart = zeros(estNodes, 1, 'int32');
    nodeCount = zeros(estNodes, 1, 'int32');
    triOrder  = int32((1:nFaces)');
    nNodes    = 1;

    stackCap   = 256;
    stackNode  = zeros(stackCap, 1, 'int32');
    stackStart = zeros(stackCap, 1, 'int32');
    stackEnd   = zeros(stackCap, 1, 'int32');
    sp = 1;
    stackNode(1)  = int32(1);
    stackStart(1) = int32(1);
    stackEnd(1)   = int32(nFaces);

    while sp > 0
        nodeId = stackNode(sp);
        sIdx   = stackStart(sp);
        eIdx   = stackEnd(sp);
        sp = sp - 1;

        tris = triOrder(sIdx:eIdx);
        nSub = numel(tris);
        bMin = min(faceMin(tris, :), [], 1);
        bMax = max(faceMax(tris, :), [], 1);
        nodeMin(nodeId, :) = bMin;
        nodeMax(nodeId, :) = bMax;

        if nSub <= maxLeafTris
            nodeStart(nodeId) = sIdx;
            nodeCount(nodeId) = int32(nSub);
            continue;
        end

        [~, splitAxis] = max(bMax - bMin);
        centers = 0.5 * (faceMin(tris, splitAxis) + faceMax(tris, splitAxis));
        [~, order] = sort(centers);
        triOrder(sIdx:eIdx) = tris(order);
        midIdx = sIdx + int32(floor(nSub / 2)) - int32(1);

        if nNodes + 2 > numel(nodeLeft)
            grow = max(numel(nodeLeft), 1024);
            nodeMin   = [nodeMin;   zeros(grow, 3, 'double')]; %#ok<AGROW> % Geometric doubling
            nodeMax   = [nodeMax;   zeros(grow, 3, 'double')]; %#ok<AGROW> % Geometric doubling
            nodeLeft  = [nodeLeft;  zeros(grow, 1, 'int32')];  %#ok<AGROW> % Geometric doubling
            nodeRight = [nodeRight; zeros(grow, 1, 'int32')];  %#ok<AGROW> % Geometric doubling
            nodeStart = [nodeStart; zeros(grow, 1, 'int32')];  %#ok<AGROW> % Geometric doubling
            nodeCount = [nodeCount; zeros(grow, 1, 'int32')];  %#ok<AGROW> % Geometric doubling
        end

        nNodes = nNodes + 1;
        leftId = int32(nNodes);
        nNodes = nNodes + 1;
        rightId = int32(nNodes);
        nodeLeft(nodeId)  = leftId;
        nodeRight(nodeId) = rightId;

        if sp + 2 > stackCap
            stackNode  = [stackNode;  zeros(stackCap, 1, 'int32')]; %#ok<AGROW> % Bounded depth growth
            stackStart = [stackStart; zeros(stackCap, 1, 'int32')]; %#ok<AGROW> % Bounded depth growth
            stackEnd   = [stackEnd;   zeros(stackCap, 1, 'int32')]; %#ok<AGROW> % Bounded depth growth
            stackCap   = stackCap * 2;
        end

        sp = sp + 1;
        stackNode(sp)  = leftId;
        stackStart(sp) = sIdx;
        stackEnd(sp)   = midIdx;
        sp = sp + 1;
        stackNode(sp)  = rightId;
        stackStart(sp) = midIdx + int32(1);
        stackEnd(sp)   = eIdx;
    end

    nodeMin   = nodeMin(1:nNodes, :);
    nodeMax   = nodeMax(1:nNodes, :);
    nodeLeft  = nodeLeft(1:nNodes);
    nodeRight = nodeRight(1:nNodes);
    nodeStart = nodeStart(1:nNodes);
    nodeCount = nodeCount(1:nNodes);
end

function sqDist = pointToTrianglesSqDist(p, a, b, c)
%POINTTOTRIANGLESSQDIST Vectorized Ericson (2004) 7-Voronoi-region point-to-triangle distance^2.
    nTris = size(a, 1);
    ab = b - a;
    ac = c - a;
    ap = p - a;

    d1 = sum(ab .* ap, 2);
    d2 = sum(ac .* ap, 2);

    bp = p - b;
    d3 = sum(ab .* bp, 2);
    d4 = sum(ac .* bp, 2);

    cp = p - c;
    d5 = sum(ab .* cp, 2);
    d6 = sum(ac .* cp, 2);

    vc = d1 .* d4 - d3 .* d2;
    vb = d5 .* d2 - d1 .* d6;
    va = d3 .* d6 - d5 .* d4;

    closest = zeros(nTris, 3);
    assigned = false(nTris, 1);

    maskA = (d1 <= 0.0) & (d2 <= 0.0);
    if any(maskA)
        closest(maskA, :) = a(maskA, :);
        assigned = assigned | maskA;
    end

    maskB = ~assigned & (d3 >= 0.0) & (d4 <= d3);
    if any(maskB)
        closest(maskB, :) = b(maskB, :);
        assigned = assigned | maskB;
    end

    maskAB = ~assigned & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0);
    if any(maskAB)
        denomAB = d1(maskAB) - d3(maskAB);
        denomAB(abs(denomAB) < 1e-15) = 1.0;
        vParam = d1(maskAB) ./ denomAB;
        closest(maskAB, :) = a(maskAB, :) + vParam .* ab(maskAB, :);
        assigned = assigned | maskAB;
    end

    maskC = ~assigned & (d6 >= 0.0) & (d5 <= d6);
    if any(maskC)
        closest(maskC, :) = c(maskC, :);
        assigned = assigned | maskC;
    end

    maskAC = ~assigned & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0);
    if any(maskAC)
        denomAC = d2(maskAC) - d6(maskAC);
        denomAC(abs(denomAC) < 1e-15) = 1.0;
        wParam = d2(maskAC) ./ denomAC;
        closest(maskAC, :) = a(maskAC, :) + wParam .* ac(maskAC, :);
        assigned = assigned | maskAC;
    end

    maskBC = ~assigned & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0);
    if any(maskBC)
        t1 = d4(maskBC) - d3(maskBC);
        t2 = d5(maskBC) - d6(maskBC);
        denomBC = t1 + t2;
        denomBC(abs(denomBC) < 1e-15) = 1.0;
        wParam = t1 ./ denomBC;
        closest(maskBC, :) = b(maskBC, :) + wParam .* (c(maskBC, :) - b(maskBC, :));
        assigned = assigned | maskBC;
    end

    maskFace = ~assigned;
    if any(maskFace)
        denomF = va(maskFace) + vb(maskFace) + vc(maskFace);
        safeDenom = denomF;
        safeDenom(abs(safeDenom) < 1e-15) = 1.0;
        vParam = vb(maskFace) ./ safeDenom;
        wParam = vc(maskFace) ./ safeDenom;
        closest(maskFace, :) = a(maskFace, :) + ...
            vParam .* ab(maskFace, :) + wParam .* ac(maskFace, :);
    end

    diffVec = p - closest;
    sqDist = sum(diffVec.^2, 2);
end

function pts = sampleMeshSurfaceUniform(meshData, nSamples, includeAllVerts)
%SAMPLEMESHSURFACEUNIFORM Deterministic area-weighted sampling over triangular faces.
    stream = RandStream('mt19937ar', 'Seed', 42);
    isUniform = isfield(meshData, 'isUniformArea') && meshData.isUniformArea;
    hasPrecomputed = isfield(meshData, 'triangleV1') && ~isempty(meshData.triangleV1);

    if isUniform
        if meshData.numFaces == 0 || meshData.uniformFaceArea <= 0
            pts = meshData.vertices;
            return;
        end
        triIds = randi(stream, meshData.numFaces, nSamples, 1);
    else
        areas = meshData.faceAreas;
        totalArea = sum(areas);
        if totalArea <= 0
            pts = meshData.vertices;
            return;
        end
        cdf = cumsum(areas) / totalArea;
        cdf(end) = 1.0;

        uTri = rand(stream, nSamples, 1);
        triIds = discretize(uTri, [0.0; cdf]);
        triIds(isnan(triIds)) = meshData.numFaces;
    end

    r1 = sqrt(rand(stream, nSamples, 1));
    r2 = rand(stream, nSamples, 1);
    w1 = 1.0 - r1;
    w2 = r1 .* (1.0 - r2);
    w3 = r1 .* r2;

    if hasPrecomputed
        v1S = meshData.triangleV1(triIds, :);
        v2S = meshData.triangleV2(triIds, :);
        v3S = meshData.triangleV3(triIds, :);
    else
        fS  = meshData.faces(triIds, :);
        v1S = meshData.vertices(fS(:, 1), :);
        v2S = meshData.vertices(fS(:, 2), :);
        v3S = meshData.vertices(fS(:, 3), :);
    end

    sampled = w1 .* v1S + w2 .* v2S + w3 .* v3S;

    % Vertex-inclusive sampling is bounded by the face count. Dense scan meshes
    % (100k+ facets) would add hundreds of thousands of points, so they keep the
    % area-weighted sample set instead.
    if (includeAllVerts && meshData.numFaces <= 20000) || (meshData.numFaces <= 4000)
        if hasPrecomputed
            centroids = (meshData.triangleV1 + meshData.triangleV2 + meshData.triangleV3) / 3.0;
        else
            fAll = meshData.faces;
            centroids = (meshData.vertices(fAll(:, 1), :) + ...
                         meshData.vertices(fAll(:, 2), :) + ...
                         meshData.vertices(fAll(:, 3), :)) / 3.0;
        end
        pts = [meshData.vertices; centroids; sampled];
    else
        pts = sampled;
    end
end

%% =========================================================================
%% REPORTING & PUBLICATION-GRADE VISUALIZATION SUITE (AGENTS.MD SECTION 4)
%% =========================================================================

function printConsoleReport(cadData, tree, metrics, targetDepth, tLoad, tBuild, tMetric, tTotal)
%PRINTCONSOLEREPORT Prints quantitative validation statistics with physical units.
    fprintf('\n-----------------------------------------------------------------\n');
    fprintf('                 SCIENTIFIC VALIDATION REPORT                    \n');
    fprintf('-----------------------------------------------------------------\n');
    fprintf(' CAD Model Name            : %s\n', cadData.modelName);
    fprintf(' Input File Format         : %s\n', cadData.format);
    fprintf(' Original Surface Facets   : %d triangles\n', cadData.numFaces);
    fprintf(' Watertight Topology       : %s\n', string(cadData.isWatertight));
    fprintf(' Target Octree Depth (L)   : %d\n', targetDepth);
    fprintf(' Equivalent Dense Grid     : %d x %d x %d (%d voxels)\n', ...
        metrics.gridResolution, metrics.gridResolution, metrics.gridResolution, metrics.denseVoxelCount);
    fprintf(' Morton Hash Table Entries : %d (Leaves: %d)\n', tree.numNodes, tree.numLeaves);
    fprintf(' Leaf Breakdown            : Empty: %d | Filled: %d | Mixed: %d\n', ...
        tree.numEmptyLeaves, tree.numFilledLeaves, tree.numMixedLeaves);
    fprintf(' 2:1 Balance (26-Nbr)      : %s\n', string(metrics.isBalanced2to1));
    fprintf('-----------------------------------------------------------------\n');
    fprintf(' Volumetric IoU (Jaccard)  : %6.4f\n', metrics.iou);
    fprintf(' Dice Similarity Coeff     : %6.4f\n', metrics.dice);
    fprintf(' Precision / Recall        : %6.4f / %6.4f\n', metrics.precision, metrics.recall);
    fprintf(' Boundary Chamfer Distance : %8.4f mm\n', metrics.chamferDistance);
    fprintf(' Boundary Hausdorff Dist   : %8.4f mm\n', metrics.hausdorffDist);
    fprintf(' Leaf Count Reduction      : %6.2f %% (vs Dense N^3 Grid)\n', metrics.compressionRatio);
    fprintf('-----------------------------------------------------------------\n');
    fprintf(' Timings                   : Load: %.2fs | Build: %.2fs | Validate: %.2fs | Total: %.2fs\n', ...
        tLoad, tBuild, tMetric, tTotal);
    fprintf('=================================================================\n\n');
end

function figureHandles = renderVisualizationSuite(cadData, tree, metrics, options)
%RENDERVISUALIZATIONSUITE Generates 3 publication-grade figures (IEEE/Nature style).
    figureHandles = struct();

    COLOR_BLUE      = [0.000, 0.447, 0.741];
    COLOR_VERMILION = [0.835, 0.369, 0.000];
    COLOR_GREEN     = [0.000, 0.620, 0.451];
    COLOR_CHARCOAL  = [0.220, 0.250, 0.300];
    COLOR_GRID      = [0.750, 0.750, 0.750];

    for figNum = [101, 102, 103, 104]
        hOld = findobj(0, 'Type', 'figure', 'Number', figNum);
        if ~isempty(hOld)
            delete(hOld);
        end
    end

    %% FIGURE 1: 3D CAD GEOMETRY & ADAPTIVE OCTREE HIERARCHY (18.2 x 6.8 cm)
    hFig1 = figure(101);
    figureHandles.hierarchyFigure = hFig1;
    set(hFig1, 'Name', 'Figure 1: CAD Surface & Adaptive Octree Hierarchy', ...
        'Units', 'centimeters', 'Position', [2, 14, 18.2, 6.8], 'Color', 'w');

    t1 = tiledlayout(hFig1, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

    ax1 = nexttile(t1);
    hold(ax1, 'on');
    patch(ax1, 'Vertices', cadData.vertices, 'Faces', cadData.faces, ...
        'FaceColor', COLOR_BLUE, 'EdgeColor', 'none', 'FaceAlpha', 0.95);
    style3DAxis(ax1, '$X$ ($\mathrm{mm}$)', '$Y$ ($\mathrm{mm}$)', '$Z$ ($\mathrm{mm}$)', COLOR_GRID);
    camlight(ax1, 'headlight');
    lighting(ax1, 'gouraud');
    title(ax1, '\textbf{(a)} Reference CAD Mesh', 'Interpreter', 'latex', 'FontSize', 9);

    ax2 = nexttile(t1);
    hold(ax2, 'on');
    [wx, wy, wz] = generateWireframeLattice(tree, tree.maxDepth);
    plot3(ax2, wx, wy, wz, 'Color', [COLOR_CHARCOAL, 0.45], 'LineWidth', 0.6);
    style3DAxis(ax2, '$X$ ($\mathrm{mm}$)', '$Y$ ($\mathrm{mm}$)', '$Z$ ($\mathrm{mm}$)', COLOR_GRID);
    title(ax2, '\textbf{(b)} 2:1 Balanced Lattice', 'Interpreter', 'latex', 'FontSize', 9);

    ax3 = nexttile(t1);
    hold(ax3, 'on');
    mixedIds = tree.mixedLeafIdx;
    mCenters = zeros(0, 3);
    mHalf    = zeros(0, 1);
    isScatterSubsampled = false;
    if ~isempty(mixedIds)
        mCenters = tree.centers(mixedIds, :);
        mHalf    = tree.halfSizes(mixedIds);
        mDepths  = double(tree.depths(mixedIds));
        nMixedAll = numel(mixedIds);
        if nMixedAll > options.maxScatterPoints
            subIdx = round(linspace(1, nMixedAll, options.maxScatterPoints));
            mPlotC = mCenters(subIdx, :);
            mPlotD = mDepths(subIdx);
            isScatterSubsampled = true;
        else
            mPlotC = mCenters;
            mPlotD = mDepths;
        end
        scatter3(ax3, mPlotC(:, 1), mPlotC(:, 2), mPlotC(:, 3), ...
            10, mPlotD, 'filled', 'MarkerEdgeColor', 'none');
        colormap(ax3, parula);
        cb = colorbar(ax3);
        clim(ax3, [1, max(2, tree.maxDepth)]);
        cb.Label.String = 'Octree Depth $l$ (-)';
        cb.Label.Interpreter = 'latex';
        cb.Label.FontSize = 8;
        cb.TickLabelInterpreter = 'latex';
    end
    style3DAxis(ax3, '$X$ ($\mathrm{mm}$)', '$Y$ ($\mathrm{mm}$)', '$Z$ ($\mathrm{mm}$)', COLOR_GRID);
    if isScatterSubsampled
        title(ax3, sprintf('\\textbf{(c)} Surface Leaves (%dk/%dk)', ...
            round(options.maxScatterPoints / 1e3), round(numel(mixedIds) / 1e3)), ...
            'Interpreter', 'latex', 'FontSize', 9);
    else
        title(ax3, '\textbf{(c)} Surface Leaf Cells', 'Interpreter', 'latex', 'FontSize', 9);
    end

    %% FIGURE 2: THREE-STATE VOLUMETRIC SOLID & CUTAWAY (18.2 x 7.8 cm)
    hFig2 = figure(102);
    figureHandles.volumetricFigure = hFig2;
    set(hFig2, 'Name', 'Figure 2: Three-State Solid & Interior Cutaway', ...
        'Units', 'centimeters', 'Position', [2, 5, 18.2, 7.8], 'Color', 'w');

    t2 = tiledlayout(hFig2, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    ax4 = nexttile(t2);
    hold(ax4, 'on');
    filledIds = tree.filledLeafIdx;
    fCenters = zeros(0, 3);
    fHalf    = zeros(0, 1);
    hFilled  = gobjects(0);
    hMixed   = gobjects(0);
    maxCubes = options.maxPatchCubes;
    isCubeSubsampled = false;

    if ~isempty(filledIds)
        fCenters = tree.centers(filledIds, :);
        fHalf    = tree.halfSizes(filledIds);
        [fPlotC, fPlotH, wasSub] = subsampleRows(fCenters, fHalf, maxCubes);
        isCubeSubsampled = isCubeSubsampled || wasSub;
        [fvV, fvF] = generateBatchCubeMesh(fPlotC, fPlotH);
        hFilled = patch(ax4, 'Vertices', fvV, 'Faces', fvF, ...
            'FaceColor', COLOR_BLUE, 'EdgeColor', [0.0, 0.25, 0.45], ...
            'LineWidth', 0.3, 'FaceAlpha', 0.85, 'DisplayName', 'Filled (Interior)');
    end

    if ~isempty(mixedIds)
        [mPlotC, mPlotH, wasSub] = subsampleRows(mCenters, mHalf, maxCubes);
        isCubeSubsampled = isCubeSubsampled || wasSub;
        [mvV, mvF] = generateBatchCubeMesh(mPlotC, mPlotH);
        hMixed = patch(ax4, 'Vertices', mvV, 'Faces', mvF, ...
            'FaceColor', COLOR_VERMILION, 'EdgeColor', [0.45, 0.18, 0.0], ...
            'LineWidth', 0.3, 'FaceAlpha', 0.92, 'DisplayName', 'Mixed (Surface)');
    end

    style3DAxis(ax4, '$X$ ($\mathrm{mm}$)', '$Y$ ($\mathrm{mm}$)', '$Z$ ($\mathrm{mm}$)', COLOR_GRID);
    camlight(ax4, 'headlight');
    lighting(ax4, 'gouraud');
    if isCubeSubsampled
        title(ax4, sprintf('\\textbf{(a)} Three-State Voxelization (capped %dk/class)', ...
            round(maxCubes / 1e3)), 'Interpreter', 'latex', 'FontSize', 9);
    else
        title(ax4, '\textbf{(a)} Three-State Voxelization', 'Interpreter', 'latex', 'FontSize', 9);
    end
    legHandles = [hFilled, hMixed];
    if ~isempty(legHandles)
        leg4 = legend(ax4, legHandles, 'Location', 'northeast', ...
            'Interpreter', 'latex', 'FontSize', 8);
        leg4.Box = 'off';
    end

    ax5 = nexttile(t2);
    hold(ax5, 'on');
    switch lower(options.slicePlane)
        case 'y'
            sliceDim = 2; sliceLabel = '$Y$';
        case 'z'
            sliceDim = 3; sliceLabel = '$Z$';
        otherwise
            sliceDim = 1; sliceLabel = '$X$';
    end
    cutCoord = tree.rootCenter(sliceDim);

    if ~isempty(filledIds)
        maskCutFilled = fCenters(:, sliceDim) <= cutCoord;
        if any(maskCutFilled)
            [cPlotC, cPlotH] = subsampleRows(fCenters(maskCutFilled, :), fHalf(maskCutFilled), maxCubes);
            [cvV, cvF] = generateBatchCubeMesh(cPlotC, cPlotH);
            patch(ax5, 'Vertices', cvV, 'Faces', cvF, 'FaceColor', COLOR_BLUE, ...
                'EdgeColor', 'none', 'FaceAlpha', 0.90);
        end
    end

    if ~isempty(mixedIds)
        maskCutMixed = mCenters(:, sliceDim) <= cutCoord;
        if any(maskCutMixed)
            [cPlotC, cPlotH] = subsampleRows(mCenters(maskCutMixed, :), mHalf(maskCutMixed), maxCubes);
            [cmV, cmF] = generateBatchCubeMesh(cPlotC, cPlotH);
            patch(ax5, 'Vertices', cmV, 'Faces', cmF, 'FaceColor', COLOR_VERMILION, ...
                'EdgeColor', 'none', 'FaceAlpha', 0.95);
        end
    end

    patch(ax5, 'Vertices', cadData.vertices, 'Faces', cadData.faces, ...
        'FaceColor', 'none', 'EdgeColor', COLOR_CHARCOAL, 'EdgeAlpha', 0.25);
    style3DAxis(ax5, '$X$ ($\mathrm{mm}$)', '$Y$ ($\mathrm{mm}$)', '$Z$ ($\mathrm{mm}$)', COLOR_GRID);
    camlight(ax5, 'headlight');
    lighting(ax5, 'gouraud');
    title(ax5, sprintf('\\textbf{(b)} Cutaway (%s $\\le %.1f\\,\\mathrm{mm}$)', sliceLabel, cutCoord), ...
        'Interpreter', 'latex', 'FontSize', 9);

    %% FIGURE 3: QUANTITATIVE VALIDATION & SCALING BENCHMARK (18.2 x 12.2 cm)
    hFig3 = figure(103);
    figureHandles.dashboardFigure = hFig3;
    set(hFig3, 'Name', 'Figure 3: Quantitative Validation & Element Scaling', ...
        'Units', 'centimeters', 'Position', [21, 5, 18.2, 12.2], 'Color', 'w');

    t3 = tiledlayout(hFig3, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    ev = metrics.depthEvolution;

    ax6 = nexttile(t3);
    hold(ax6, 'on');
    pIou  = plot(ax6, ev.depths, ev.iou,  '-o', 'Color', COLOR_BLUE, ...
        'LineWidth', 1.6, 'MarkerSize', 5, 'MarkerFaceColor', COLOR_BLUE, ...
        'DisplayName', 'Volumetric IoU');
    pDice = plot(ax6, ev.depths, ev.dice, '--s', 'Color', COLOR_GREEN, ...
        'LineWidth', 1.5, 'MarkerSize', 5, 'MarkerFaceColor', 'w', ...
        'DisplayName', 'Dice Score');
    style2DAxis(ax6, COLOR_GRID);
    ylim(ax6, [0, 1.05]);
    xlabel(ax6, 'Octree Depth $l$ (-)', 'Interpreter', 'latex', 'FontSize', 9);
    ylabel(ax6, 'Overlap Metric (-)', 'Interpreter', 'latex', 'FontSize', 9);
    title(ax6, '\textbf{(a)} Volumetric Accuracy vs.\ Depth', 'Interpreter', 'latex', 'FontSize', 9);
    leg6 = legend(ax6, [pIou, pDice], 'Location', 'southeast', ...
        'Interpreter', 'latex', 'FontSize', 8);
    leg6.Box = 'off';

    ax7 = nexttile(t3);
    hold(ax7, 'on');
    validErr = isfinite(ev.chamferError) & (ev.chamferError > 0);
    if any(validErr)
        pErr = plot(ax7, ev.depths(validErr), ev.chamferError(validErr), '-s', ...
            'Color', COLOR_VERMILION, 'LineWidth', 1.6, 'MarkerSize', 5, ...
            'MarkerFaceColor', COLOR_VERMILION, 'DisplayName', 'Boundary Chamfer');
        cellSizes = tree.rootSize ./ (2.^ev.depths(validErr));
        refSlope  = 0.5 * cellSizes;
        pRef = plot(ax7, ev.depths(validErr), refSlope, ':', ...
            'Color', COLOR_CHARCOAL, 'LineWidth', 1.2, 'DisplayName', '$\frac{1}{2} h_l$ Slope');
        set(ax7, 'YScale', 'log');
        leg7 = legend(ax7, [pErr, pRef], 'Location', 'northeast', ...
            'Interpreter', 'latex', 'FontSize', 8);
        leg7.Box = 'off';
    end
    style2DAxis(ax7, COLOR_GRID);
    xlabel(ax7, 'Octree Depth $l$ (-)', 'Interpreter', 'latex', 'FontSize', 9);
    ylabel(ax7, 'Chamfer Distance ($\mathrm{mm}$)', 'Interpreter', 'latex', 'FontSize', 9);
    title(ax7, '\textbf{(b)} Boundary Surface Convergence', 'Interpreter', 'latex', 'FontSize', 9);

    ax8 = nexttile(t3);
    hold(ax8, 'on');
    gridResVec = 2.^ev.depths;
    pDense = plot(ax8, gridResVec, ev.denseEquivalent, '--d', ...
        'Color', COLOR_VERMILION, 'LineWidth', 1.4, 'MarkerSize', 4.5, ...
        'DisplayName', 'Dense Grid ($N^3$)');
    pOct   = plot(ax8, gridResVec, ev.numNodes, '-o', ...
        'Color', COLOR_BLUE, 'LineWidth', 1.6, 'MarkerSize', 5, ...
        'MarkerFaceColor', COLOR_BLUE, 'DisplayName', 'Hash-Table Nodes');
    set(ax8, 'XScale', 'log', 'YScale', 'log');
    style2DAxis(ax8, COLOR_GRID);
    xlabel(ax8, 'Equivalent Grid Resolution $N = 2^l$ (-)', 'Interpreter', 'latex', 'FontSize', 9);
    ylabel(ax8, 'Element Count (-)', 'Interpreter', 'latex', 'FontSize', 9);
    title(ax8, '\textbf{(c)} Element Count Scaling', 'Interpreter', 'latex', 'FontSize', 9);
    leg8 = legend(ax8, [pDense, pOct], 'Location', 'northwest', ...
        'Interpreter', 'latex', 'FontSize', 8);
    leg8.Box = 'off';

    ax9 = nexttile(t3);
    axis(ax9, 'off');
    title(ax9, '\textbf{(d)} Validation Summary', 'Interpreter', 'latex', 'FontSize', 9);

    watertightStr = 'No';
    if cadData.isWatertight
        watertightStr = 'Yes';
    end
    balancedStr = 'No';
    if metrics.isBalanced2to1
        balancedStr = 'Yes';
    end

    summaryLines = {
        sprintf('\\textbf{Model:} %s', escapeTexText(cadData.modelName));
        sprintf('\\textbf{Grid:} $%d^3$ (%d leaves vs.\\ %d dense)', ...
            metrics.gridResolution, tree.numLeaves, metrics.denseVoxelCount);
        sprintf('\\textbf{Leaves:} %d Empty $|$ %d Filled $|$ %d Mixed', ...
            tree.numEmptyLeaves, tree.numFilledLeaves, tree.numMixedLeaves);
        sprintf('\\textbf{IoU / Dice:} %.4f / %.4f', metrics.iou, metrics.dice);
        sprintf('\\textbf{Precision / Recall:} %.4f / %.4f', metrics.precision, metrics.recall);
        sprintf('\\textbf{Chamfer / Hausdorff:} %.4f / %.4f $\\mathrm{mm}$', ...
            metrics.chamferDistance, metrics.hausdorffDist);
        sprintf('\\textbf{Leaf Reduction:} %.2f\\%%', metrics.compressionRatio);
        sprintf('\\textbf{Watertight / 2:1 (26-Nbr):} %s / %s', watertightStr, balancedStr)
    };

    text(ax9, 0.02, 0.50, summaryLines, 'Interpreter', 'latex', ...
        'FontSize', 8, 'VerticalAlignment', 'middle', 'Color', COLOR_CHARCOAL);

    %% FIGURE 4: 2D CROSS-SECTION DEPTH SCALING & 2:1 SLICE AUDIT (18.2 x 9.6 cm)
    hFig4 = renderCrossSectionAuditFigure(cadData, tree, options);
    figureHandles.sectionAuditFigure = hFig4;

    if options.exportFigures
        if ~isfolder(options.outputDir)
            mkdir(options.outputDir);
        end
        exportgraphics(hFig1, fullfile(options.outputDir, 'figure1_octree_hierarchy.png'), 'Resolution', 300);
        exportgraphics(hFig2, fullfile(options.outputDir, 'figure2_volumetric_cutaway.png'), 'Resolution', 300);
        exportgraphics(hFig3, fullfile(options.outputDir, 'figure3_validation_dashboard.pdf'), 'ContentType', 'vector');
        exportgraphics(hFig3, fullfile(options.outputDir, 'figure3_validation_dashboard.png'), 'Resolution', 300);
        exportgraphics(hFig4, fullfile(options.outputDir, 'figure4_section_scaling_audit.png'), 'Resolution', 300);
        if options.verbose
            fprintf('[Export] Figures exported to: %s\n', options.outputDir);
        end
    end
end

function hFig4 = renderCrossSectionAuditFigure(cadData, tree, options)
%RENDERCROSSSECTIONAUDITFIGURE Figure 104: 2D slice scaling and 2:1 audit.
%   Subplot (a) draws every leaf cell cut by the plane, colored by octree
%   depth, with the numeric level L<d> and the cell width in mm. Subplot (b)
%   draws the same cells by occupancy state (Empty / Filled / Mixed) and
%   marks every touching leaf pair whose depth differs by more than one
%   level, i.e. a 2:1 balance break on the slice plane.
    COLOR_BLUE      = [0.000, 0.447, 0.741];
    COLOR_VERMILION = [0.835, 0.369, 0.000];
    COLOR_CHARCOAL  = [0.220, 0.250, 0.300];
    COLOR_GRID      = [0.750, 0.750, 0.750];
    COLOR_EMPTY     = [0.880, 0.880, 0.880];
    COLOR_FLAG      = [0.850, 0.100, 0.100];

    % State codes repeat STATE_FILLED / STATE_MIXED of the main function.
    STATE_FILLED = 1;
    STATE_MIXED  = 2;

    [sliceDim, uDim, vDim] = slicePlaneDimensions(options.slicePlane);
    axisLabels = {'$X$ ($\mathrm{mm}$)', '$Y$ ($\mathrm{mm}$)', '$Z$ ($\mathrm{mm}$)'};

    cutCoord = cadData.minCorner(sliceDim) + options.sliceRatio * cadData.extents(sliceDim);
    [uCells, vCells, halfCells, depthCells, stateCells, sLow, sHigh] = ...
        sliceLeafCells(tree, sliceDim, uDim, vDim, cutCoord);
    numCells = numel(depthCells);

    hFig4 = figure(104);
    set(hFig4, 'Name', 'Figure 4: Cross-Section Depth Scaling & 2:1 Slice Audit', ...
        'Units', 'centimeters', 'Position', [40, 3, 18.2, 10.4], 'Color', 'w');
    t4 = tiledlayout(hFig4, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

    if numCells == 0
        axEmpty = nexttile(t4);
        axis(axEmpty, 'off');
        title(axEmpty, sprintf( ...
            '\\textbf{No leaf cell intersects the %s = %.3f mm plane}', ...
            char(upper(options.slicePlane(1))), cutCoord), ...
            'Interpreter', 'latex', 'FontSize', 9);
        return
    end

    uLow  = uCells - halfCells;
    uHigh = uCells + halfCells;
    vLow  = vCells - halfCells;
    vHigh = vCells + halfCells;

    %% SUBPLOT (a): DEPTH SCALING, CELL WIDTH IN mm & CAD CONTOUR
    axA = nexttile(t4);
    hold(axA, 'on');
    [aVerts, aFaces] = sliceRectangleMesh(uCells, vCells, halfCells);
    patch(axA, 'Faces', aFaces, 'Vertices', aVerts, ...
        'FaceVertexCData', depthCells, 'FaceColor', 'flat', ...
        'EdgeColor', COLOR_CHARCOAL, 'LineWidth', 0.25);

    depthTop = max(2, max([tree.maxDepth, max(depthCells)]));
    colormap(axA, parula(depthTop));
    clim(axA, [1, depthTop]);
    cbA = colorbar(axA);
    cbA.Label.String = 'Octree Depth $L$ (-)';
    cbA.Label.Interpreter = 'latex';
    cbA.Label.FontSize = 8;
    depthTicks = unique(depthCells(:))';
    cbA.Ticks = depthTicks;
    cbA.TickLabels = compose('L%d', depthTicks);
    cbA.TickLabelInterpreter = 'none';

    [segU, segV] = cadSliceSegments(cadData, sliceDim, uDim, vDim, cutCoord);
    if ~isempty(segU)
        plot(axA, segU, segV, '-', 'Color', COLOR_CHARCOAL, 'LineWidth', 0.7);
    end

    if options.annotateSlice
        % Label the largest cells first and keep a minimum spacing so the
        % numbers stay legible at every depth.
        viewSpan = max(max(uHigh) - min(uLow), max(vHigh) - min(vLow));
        viewSpan = max(viewSpan, eps);
        labelHalfU = 0.072 * viewSpan;
        labelHalfV = 0.034 * viewSpan;
        [~, orderSize] = sort(2 * halfCells, 'descend');
        maxLabels = 30;
        placedU = zeros(0, 1);
        placedV = zeros(0, 1);
        for k = orderSize'
            if numel(placedU) >= maxLabels
                break
            end
            crowded = abs(uCells(k) - placedU) < 2 * labelHalfU & ...
                      abs(vCells(k) - placedV) < 2 * labelHalfV;
            if any(crowded)
                continue
            end
            placedU(end + 1, 1) = uCells(k); %#ok<AGROW>
            placedV(end + 1, 1) = vCells(k); %#ok<AGROW>
            text(axA, uCells(k), vCells(k), ...
                sprintf('L%d\n%.2f mm', depthCells(k), 2 * halfCells(k)), ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'middle', ...
                'FontName', 'Helvetica', 'FontSize', 5.5, ...
                'Color', COLOR_CHARCOAL);
        end
    end

    styleSectionAxis(axA, axisLabels{uDim}, axisLabels{vDim}, COLOR_GRID, ...
        uLow, uHigh, vLow, vHigh);
    title(axA, sprintf( ...
        '\\textbf{(a) Depth Scaling at}\\ $%s = %.2f\\,\\mathrm{mm}$ (%d cells)', ...
        char(upper(options.slicePlane(1))), cutCoord, numCells), ...
        'Interpreter', 'latex', 'FontSize', 9);

    %% SUBPLOT (b): THREE-STATE OCCUPANCY & 2:1 SLICE AUDIT
    axB = nexttile(t4);
    hold(axB, 'on');
    faceColors = repmat(COLOR_EMPTY, numCells, 1);
    isFilled = stateCells == STATE_FILLED;
    isMixed  = stateCells == STATE_MIXED;
    faceColors(isFilled, :) = repmat(COLOR_BLUE, nnz(isFilled), 1);
    faceColors(isMixed, :)  = repmat(COLOR_VERMILION, nnz(isMixed), 1);
    patch(axB, 'Faces', aFaces, 'Vertices', aVerts, ...
        'FaceVertexCData', faceColors, 'FaceColor', 'flat', ...
        'EdgeColor', COLOR_CHARCOAL, 'LineWidth', 0.25);

    if ~isempty(segU)
        plot(axB, segU, segV, '-', 'Color', [0.10, 0.10, 0.10], 'LineWidth', 0.7);
    end

    [pairA, pairB] = sliceTouchingPairs(uLow, uHigh, vLow, vHigh, sLow, sHigh);
    numPairs = numel(pairA);
    violMask = false(numPairs, 1);
    if numPairs > 0
        violMask = abs(depthCells(pairA) - depthCells(pairB)) > 1;
    end
    numViol = nnz(violMask);

    if numViol > 0
        idxViol = find(violMask);
        xSeg = nan(3 * numViol, 1);
        ySeg = nan(3 * numViol, 1);
        slot = reshape(1:3 * numViol, 3, numViol);
        xSeg(slot(1, :)) = uCells(pairA(idxViol));
        ySeg(slot(1, :)) = vCells(pairA(idxViol));
        xSeg(slot(2, :)) = uCells(pairB(idxViol));
        ySeg(slot(2, :)) = vCells(pairB(idxViol));
        plot(axB, xSeg, ySeg, '-o', 'Color', COLOR_FLAG, 'LineWidth', 1.1, ...
            'MarkerSize', 2.5, 'MarkerFaceColor', COLOR_FLAG, 'MarkerEdgeColor', 'none');
    end

    hLegEmpty = patch(axB, 'XData', NaN, 'YData', NaN, 'FaceColor', COLOR_EMPTY, ...
        'EdgeColor', COLOR_CHARCOAL, 'DisplayName', 'Empty');
    hLegFill = patch(axB, 'XData', NaN, 'YData', NaN, 'FaceColor', COLOR_BLUE, ...
        'EdgeColor', COLOR_CHARCOAL, 'DisplayName', 'Filled');
    hLegMix = patch(axB, 'XData', NaN, 'YData', NaN, 'FaceColor', COLOR_VERMILION, ...
        'EdgeColor', COLOR_CHARCOAL, 'DisplayName', 'Mixed');
    legB = legend(axB, [hLegEmpty, hLegFill, hLegMix], 'Location', 'northeast', ...
        'FontSize', 7);
    legB.Box = 'off';
    legB.ItemTokenSize = [8, 8];

    styleSectionAxis(axB, axisLabels{uDim}, axisLabels{vDim}, COLOR_GRID, ...
        uLow, uHigh, vLow, vHigh);
    title(axB, sprintf( ...
        '\\textbf{(b) Occupancy \\& 2:1 Audit:}\\ %d pairs, %d violation(s)', ...
        numPairs, numViol), 'Interpreter', 'latex', 'FontSize', 9);
end

function [uCells, vCells, halfCells, depthCells, stateCells, sLow, sHigh] = ...
        sliceLeafCells(tree, sliceDim, uDim, vDim, cutCoord)
%SLICELEAFCELLS Leaf cells whose interval in SLICEDIM touches CUTCOORD.
    leafMask = tree.isLeaf;
    if ~any(leafMask)
        uCells = zeros(0, 1); vCells = zeros(0, 1);
        halfCells = zeros(0, 1); depthCells = zeros(0, 1); stateCells = zeros(0, 1);
        sLow = zeros(0, 1); sHigh = zeros(0, 1);
        return
    end

    centers   = tree.centers(leafMask, :);
    halfSizes = tree.halfSizes(leafMask);
    depths    = double(tree.depths(leafMask));
    states    = double(tree.states(leafMask));

    hits = (centers(:, sliceDim) - halfSizes) <= cutCoord & ...
           (centers(:, sliceDim) + halfSizes) >= cutCoord;

    uCells     = centers(hits, uDim);
    vCells     = centers(hits, vDim);
    halfCells  = halfSizes(hits);
    depthCells = depths(hits);
    stateCells = states(hits);
    sLow  = centers(hits, sliceDim) - halfCells;
    sHigh = centers(hits, sliceDim) + halfCells;
end

function [vert2D, face2D] = sliceRectangleMesh(uCells, vCells, halfCells)
%SLICERECTANGLEMESH Quad mesh of the in-plane footprint of each cell.
    numCells = numel(uCells);
    quad = [-1, -1; 1, -1; 1, 1; -1, 1];
    vert2D = repmat(quad, numCells, 1) .* repelem(halfCells, 4, 1) + ...
        repelem([uCells, vCells], 4, 1);
    face2D = repmat(1:4, numCells, 1) + (0:numCells - 1)' * 4;
end

function [segU, segV] = cadSliceSegments(cadData, sliceDim, uDim, vDim, cutCoord)
%CADSLICESEGMENTS Exact triangle-plane intersection segments of the CAD mesh.
%   Each triangle with vertices on both sides of the plane gives one segment.
%   Vertices that lie exactly on the plane move by a tiny epsilon so that the
%   classification stays consistent. Groups are separated by NaN.
    segU = zeros(0, 1);
    segV = zeros(0, 1);
    if isempty(cadData.faces) || isempty(cadData.vertices)
        return
    end

    V = cadData.vertices;
    F = cadData.faces;
    dAll = V(:, sliceDim) - cutCoord;
    tol  = 1e-12 * max(1, max(abs(V(:, sliceDim))));

    candidate = (min(dAll(F), [], 2) <= 0) & (max(dAll(F), [], 2) >= 0);
    F = F(candidate, :);
    if isempty(F)
        return
    end

    numF = size(F, 1);
    dTri = dAll(F);
    dTri(abs(dTri) < tol) = tol;
    ptsU = reshape(V(F, uDim), size(F));
    ptsV = reshape(V(F, vDim), size(F));

    edgeList = [1, 2; 2, 3; 3, 1];
    ptsX = nan(numF, 3);
    ptsY = nan(numF, 3);
    onEdge = false(numF, 3);
    for e = 1:3
        ia = edgeList(e, 1);
        ib = edgeList(e, 2);
        dA = dTri(:, ia);
        dB = dTri(:, ib);
        onEdge(:, e) = (dA > 0) ~= (dB > 0);
        t = dA ./ (dA - dB);
        ptsX(:, e) = ptsU(:, ia) + t .* (ptsU(:, ib) - ptsU(:, ia));
        ptsY(:, e) = ptsV(:, ia) + t .* (ptsV(:, ib) - ptsV(:, ia));
    end

    keep = find(sum(onEdge, 2) == 2);
    if isempty(keep)
        return
    end
    edgeNumbers = repmat(1:3, numF, 1);
    firstEdge = min(edgeNumbers .* onEdge + 3 * ~onEdge, [], 2);
    secondEdge = max(edgeNumbers .* onEdge, [], 2);

    x1 = ptsX(sub2ind([numF, 3], keep, firstEdge(keep)));
    y1 = ptsY(sub2ind([numF, 3], keep, firstEdge(keep)));
    x2 = ptsX(sub2ind([numF, 3], keep, secondEdge(keep)));
    y2 = ptsY(sub2ind([numF, 3], keep, secondEdge(keep)));

    numSeg = numel(keep);
    slot = reshape(1:3 * numSeg, 3, numSeg);
    segU = nan(3 * numSeg, 1);
    segV = nan(3 * numSeg, 1);
    segU(slot(1, :)) = x1;
    segV(slot(1, :)) = y1;
    segU(slot(2, :)) = x2;
    segV(slot(2, :)) = y2;
end

function [pairA, pairB] = sliceTouchingPairs(uLow, uHigh, vLow, vHigh, sLow, sHigh)
%SLICETOUCHINGPAIRS Leaf pairs that touch on the slice plane.
%   Cells are binned on the finest in-plane resolution; every bin entry pairs
%   with the entries of its eight neighbouring bins. This finds face, edge
%   and corner contact. Pairs that are apart along the slice normal are
%   dropped, so only true 26-neighbour contact remains. Each unordered pair
%   appears once.
    pairA = zeros(0, 1);
    pairB = zeros(0, 1);
    uLow  = uLow(:);
    uHigh = uHigh(:);
    vLow  = vLow(:);
    vHigh = vHigh(:);
    sLow  = sLow(:);
    sHigh = sHigh(:);
    numCells = numel(uLow);
    if numCells < 2
        return
    end

    uMin = min(uLow);
    vMin = min(vLow);
    finest = min([uHigh - uLow; vHigh - vLow]);
    uSpan = max(uHigh) - uMin;
    vSpan = max(vHigh) - vMin;
    binSize = max([finest, uSpan / 512, vSpan / 512]);
    if ~(binSize > 0) || ~isfinite(binSize)
        return
    end
    nU = max(1, ceil(uSpan / binSize));
    nV = max(1, ceil(vSpan / binSize));

    entryVox  = zeros(numCells * 4, 1);
    entryCell = zeros(numCells * 4, 1);
    numEntries = 0;
    for c = 1:numCells
        iu = (floor((uLow(c) - uMin) / binSize) + 1):(ceil((uHigh(c) - uMin) / binSize));
        iv = (floor((vLow(c) - vMin) / binSize) + 1):(ceil((vHigh(c) - vMin) / binSize));
        iu = iu(iu >= 1 & iu <= nU);
        iv = iv(iv >= 1 & iv <= nV);
        if isempty(iu) || isempty(iv)
            continue
        end
        ii = repmat(iu(:)', numel(iv), 1);
        jj = repmat(iv(:), 1, numel(iu));
        numNew = numel(ii);
        if numEntries + numNew > numel(entryVox)
            growSize  = max(numel(entryVox), numNew);
            entryVox  = [entryVox;  zeros(growSize, 1)];            %#ok<AGROW> % Geometric doubling
            entryCell = [entryCell; zeros(growSize, 1)];            %#ok<AGROW> % Geometric doubling
        end
        rows = (numEntries + 1):(numEntries + numNew);
        entryVox(rows)  = ii(:) + (jj(:) - 1) * nU;
        entryCell(rows) = c;
        numEntries = numEntries + numNew;
    end
    entryVox  = entryVox(1:numEntries);
    entryCell = entryCell(1:numEntries);
    if numEntries < 2
        return
    end

    numVoxels = nU * nV;
    [sortedVox, order] = sort(entryVox);
    sortedCell = entryCell(order);
    counts = accumarray(sortedVox, 1, [numVoxels, 1]);
    starts = cumsum([1; counts(1:end - 1)]);

    iu = mod(entryVox - 1, nU) + 1;
    iv = (entryVox - iu) / nU + 1;

    pairCellsA = cell(8, 1);
    pairCellsB = cell(8, 1);
    dirIdx = 0;
    for du = [-1, 0, 1]
        for dv = [-1, 0, 1]
            if du == 0 && dv == 0
                continue
            end
            ju = iu + du;
            jv = iv + dv;
            ok = ju >= 1 & ju <= nU & jv >= 1 & jv <= nV;
            if ~any(ok)
                continue
            end
            targetVox = ju(ok) + (jv(ok) - 1) * nU;
            ownCell   = entryCell(ok);
            hitCount  = counts(targetVox);
            keepHit   = hitCount > 0;
            if ~any(keepHit)
                continue
            end
            hitCount  = hitCount(keepHit);
            targetVox = targetVox(keepHit);
            ownCell   = ownCell(keepHit);
            total = sum(hitCount);
            offsets = (1:total)' - reshape(repelem(cumsum([1; hitCount(1:end - 1)]), hitCount), [], 1);
            pos = starts(reshape(repelem(targetVox, hitCount), [], 1)) + offsets;
            dirIdx = dirIdx + 1;
            pairCellsA{dirIdx} = reshape(repelem(ownCell, hitCount), [], 1);
            pairCellsB{dirIdx} = sortedCell(pos);
        end
    end
    pairCellA = vertcat(pairCellsA{1:dirIdx});
    pairCellB = vertcat(pairCellsB{1:dirIdx});
    if isempty(pairCellA)
        return
    end

    keepSelf = pairCellA ~= pairCellB;
    pairCellA = pairCellA(keepSelf);
    pairCellB = pairCellB(keepSelf);
    if isempty(pairCellA)
        return
    end

    lo = min(pairCellA, pairCellB);
    hi = max(pairCellA, pairCellB);
    uniquePairs = unique([lo, hi], 'rows');
    pairA = uniquePairs(:, 1);
    pairB = uniquePairs(:, 2);

    % Confirm exact contact in all three axes. The bin search is a candidate
    % filter only, so this step removes rounded-bin false neighbours.
    touchTol = 1e-9 * max([1; max(sHigh); max(uHigh); max(vHigh)]);
    gapU = max(uLow(pairA), uLow(pairB)) - min(uHigh(pairA), uHigh(pairB));
    gapV = max(vLow(pairA), vLow(pairB)) - min(vHigh(pairA), vHigh(pairB));
    gapS = max(sLow(pairA), sLow(pairB)) - min(sHigh(pairA), sHigh(pairB));
    touching = gapU <= touchTol & gapV <= touchTol & gapS <= touchTol;
    pairA = pairA(touching);
    pairB = pairB(touching);
end

function styleSectionAxis(ax, xLab, yLab, gridColor, uLow, uHigh, vLow, vHigh)
%STYLESECTIONAXIS Equal-aspect 2D axis for the cross-section figure.
    set(ax, 'FontName', 'Helvetica', 'FontSize', 8, 'LineWidth', 0.8, ...
        'TickDir', 'out', 'Box', 'off', 'TickLabelInterpreter', 'latex', ...
        'GridColor', gridColor);
    axis(ax, 'equal');
    grid(ax, 'on');
    ax.GridAlpha = 0.20;
    xlabel(ax, xLab, 'Interpreter', 'latex', 'FontSize', 8);
    ylabel(ax, yLab, 'Interpreter', 'latex', 'FontSize', 8);
    padU = max(1e-6, 0.03 * (max(uHigh) - min(uLow)));
    padV = max(1e-6, 0.03 * (max(vHigh) - min(vLow)));
    xlim(ax, [min(uLow) - padU, max(uHigh) + padU]);
    ylim(ax, [min(vLow) - padV, max(vHigh) + padV]);
end

function [sliceDim, uDim, vDim] = slicePlaneDimensions(planeName)
%SLICEPLANEDIMENSIONS Plane normal axis and the two in-plane axes.
    switch lower(planeName)
        case 'y'
            sliceDim = 2; uDim = 1; vDim = 3;
        case 'z'
            sliceDim = 3; uDim = 1; vDim = 2;
        otherwise
            sliceDim = 1; uDim = 2; vDim = 3;
    end
end

function style2DAxis(ax, gridColor)
%STYLE2DAXIS Applies publication-grade styling to 2D axes.
    set(ax, 'FontName', 'Helvetica', 'FontSize', 8, 'LineWidth', 0.8, ...
        'TickDir', 'out', 'Box', 'off', 'XMinorTick', 'on', 'YMinorTick', 'on', ...
        'TickLabelInterpreter', 'latex', 'GridColor', gridColor);
    grid(ax, 'on');
    ax.GridAlpha = 0.20;
end

function style3DAxis(ax, xLab, yLab, zLab, gridColor)
%STYLE3DAXIS Applies publication-grade styling and equal aspect ratio to 3D axes.
    view(ax, 3);
    axis(ax, 'equal');
    daspect(ax, [1, 1, 1]);
    set(ax, 'FontName', 'Helvetica', 'FontSize', 8, 'LineWidth', 0.8, ...
        'TickDir', 'out', 'TickLabelInterpreter', 'latex', 'GridColor', gridColor);
    grid(ax, 'on');
    ax.GridAlpha = 0.20;
    xlabel(ax, xLab, 'Interpreter', 'latex', 'FontSize', 8);
    ylabel(ax, yLab, 'Interpreter', 'latex', 'FontSize', 8);
    zlabel(ax, zLab, 'Interpreter', 'latex', 'FontSize', 8);
end

function outStr = escapeTexText(inStr)
%ESCAPETEXTEXT Escapes underscores and special characters for LaTeX text rendering.
    outStr = strrep(char(inStr), '\', '\\');
    outStr = strrep(outStr, '_', '\_');
    outStr = strrep(outStr, '%', '\%');
end

function [allV, allF] = generateBatchCubeMesh(centers, halfSizes)
%GENERATEBATCHCUBEMESH Vectorized batch generation of cube patch meshes.
    numCubes = size(centers, 1);
    if numCubes == 0
        allV = zeros(0, 3);
        allF = zeros(0, 4);
        return;
    end

    if isscalar(halfSizes)
        halfSizes = repmat(halfSizes, numCubes, 1);
    end

    unitV = [-1, -1, -1;  1, -1, -1;  1,  1, -1; -1,  1, -1; ...
             -1, -1,  1;  1, -1,  1;  1,  1,  1; -1,  1,  1];
    unitF = [1, 2, 3, 4; 5, 6, 7, 8; 1, 2, 6, 5; 2, 3, 7, 6; 3, 4, 8, 7; 4, 1, 5, 8];

    allV = repmat(unitV, numCubes, 1) .* repelem(halfSizes, 8, 3) + repelem(centers, 8, 1);
    baseF = repmat(unitF, numCubes, 1);
    offsets = repelem((0:numCubes - 1)' * 8, 6, 4);
    allF = baseF + offsets;
end

function [outCenters, outHalf, isSubsampled] = subsampleRows(centers, halfSizes, maxCount)
%SUBSAMPLEROWS Deterministically caps rendered rows for safe graphics memory.
    nRows = size(centers, 1);
    if nRows > maxCount
        idx = round(linspace(1, nRows, maxCount));
        outCenters   = centers(idx, :);
        outHalf      = halfSizes(idx);
        isSubsampled = true;
    else
        outCenters   = centers;
        outHalf      = halfSizes;
        isSubsampled = false;
    end
end

function [wireX, wireY, wireZ] = generateWireframeLattice(tree, maxDepth)
%GENERATEWIREFRAMELATTICE Vectorized 3D wireframe generation directly from SoA arrays.
    plotMask = (tree.depths >= uint8(1)) & (tree.depths <= uint8(maxDepth));
    plotIds  = find(plotMask);
    nPlot    = numel(plotIds);
    if nPlot == 0
        wireX = [];
        wireY = [];
        wireZ = [];
        return;
    end

    if nPlot > 15000
        plotDepths  = tree.depths(plotIds);
        cutoff      = uint8(min(maxDepth - 1, 5));
        coarseIds   = plotIds(plotDepths <= cutoff);
        fineIds     = plotIds(plotDepths > cutoff);
        nFine = min(numel(fineIds), 15000 - numel(coarseIds));
        if nFine > 0
            idxF    = round(linspace(1, numel(fineIds), nFine));
            plotIds = [coarseIds(:); fineIds(idxF(:))];
        else
            plotIds = coarseIds;
        end
        nPlot = numel(plotIds);
    end

    unitV = [-1, -1, -1;  1, -1, -1;  1,  1, -1; -1,  1, -1; ...
             -1, -1,  1;  1, -1,  1;  1,  1,  1; -1,  1,  1];
    seq = [1, 2, 3, 4, 1, 5, 6, 7, 8, 5, NaN, 2, 6, NaN, 3, 7, NaN, 4, 8, NaN];
    seqClean = seq;
    seqClean(isnan(seqClean)) = 9;

    centers  = tree.centers(plotIds, :);
    halves   = tree.halfSizes(plotIds);
    allPts   = zeros(nPlot * 20, 3);
    for idx = 1:nPlot
        c  = centers(idx, :);
        hs = halves(idx);
        boxV = [unitV * hs + c; NaN, NaN, NaN];
        rowIdx = (idx - 1) * 20 + (1:20);
        allPts(rowIdx, :) = boxV(seqClean, :);
    end

    wireX = allPts(:, 1);
    wireY = allPts(:, 2);
    wireZ = allPts(:, 3);
end
