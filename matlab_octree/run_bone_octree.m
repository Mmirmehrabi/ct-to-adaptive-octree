%RUN_BONE_OCTREE Dual-mode bone CT / micro-CT surface extraction and octree runner.
%
%   Configures and executes 3D bone surface extraction from either:
%     1. 'nifti'     : NIfTI CT volume (.nii or .nii.gz) via niftiread/niftiinfo
%     2. 'tif_stack' : Micro-CT .tif/.tiff slice stack with optional .info/.xtekct
%
%   The extracted, physically scaled triangular surface mesh (vertices, faces)
%   is passed directly to octree(meshStruct, targetDepth, options).
%
%   Configuration:
%       Edit the parameters in Section 1 below to select inputMode and paths.

%% -------------------------------------------------------------------------
%% 1. USER CONFIGURATION
%% -------------------------------------------------------------------------
inputMode = 'nifti'; % 'nifti' or 'tif_stack'

% Mode A: NIfTI CT Volume (.nii / .nii.gz)
niftiFilePath = fullfile(pwd, 'Elbow_Joint_Region_CT.nii');

% Mode B: Micro-CT TIF Slice Stack + Optional .info / .xtekct Metadata
tifFolderPath = fullfile(pwd, 'SNM_44262_HRU');
tifInfoPath   = ''; % Optional explicit path; leave empty to auto-detect in tifFolderPath

% Segmentation, Spacing, Preprocessing & Octree Parameters
cfg = struct();
cfg.niftiBoneThresholdHU  = 300.0;           % Bone intensity/HU threshold for NIfTI
cfg.tifTargetLabels       = [];              % e.g. [1, 2] for label masks; [] for threshold
cfg.tifIntensityThreshold = [];              % Manual threshold for raw TIF; [] for auto/Otsu
cfg.defaultVoxelSpacingMm = [1.0, 1.0, 1.0]; % Fallback [dx, dy, dz] in mm
cfg.enableCrop            = true;            % Tight-crop volume around segmented bone
cfg.roiPaddingVoxels      = 2;               % Padding voxels around cropped bounding box
cfg.downsampleFactor      = 1;               % Integer stride >= 1 (1 = full resolution)
cfg.enableSmoothing       = true;            % Apply 3x3x3 box smoothing before isosurface
cfg.maxSurfaceFaces       = 40000;           % reducepatch target cap for runtime/memory
cfg.targetDepth           = 7;               % Octree depth 7 (128^3 equivalent grid)
cfg.octreeOptions         = struct( ...
    'visualize',  true, ...
    'verbose',    true, ...
    'slicePlane', 'z');

%% -------------------------------------------------------------------------
%% 2. PIPELINE EXECUTION
%% -------------------------------------------------------------------------
[boneResults, boneTree, boneMetrics, boneMesh] = executeBoneOctreePipeline( ...
    inputMode, niftiFilePath, tifFolderPath, tifInfoPath, cfg);

%% =========================================================================
%% LOCAL PIPELINE FUNCTIONS
%% =========================================================================

function [results, tree, metrics, meshStruct] = executeBoneOctreePipeline( ...
    inputMode, niftiFilePath, tifFolderPath, tifInfoPath, cfg)
%EXECUTEBONEOCTREEPIPELINE Orchestrates loading, segmentation, meshing, and octree.
    arguments
        inputMode (1,1) string
        niftiFilePath (1,1) string
        tifFolderPath (1,1) string
        tifInfoPath (1,1) string
        cfg (1,1) struct
    end

    switch lower(inputMode)
        case "nifti"
            [boneMask, voxelSpacingMm, modelName, formatLabel] = ...
                loadNiftiBoneVolume(niftiFilePath, cfg);
        case "tif_stack"
            [boneMask, voxelSpacingMm, modelName, formatLabel] = ...
                loadTifStackBoneVolume(tifFolderPath, tifInfoPath, cfg);
        otherwise
            error('BoneOctree:InvalidInputMode', ...
                'Unsupported inputMode "%s". Use ''nifti'' or ''tif_stack''.', inputMode);
    end

    if ~any(boneMask, 'all')
        error('BoneOctree:EmptyMask', ...
            'Segmented bone mask is empty. Check threshold/label settings.');
    end

    [vertsMm, faces] = extractBoneSurfaceMesh(boneMask, voxelSpacingMm, cfg);

    meshStruct = struct( ...
        'vertices',  double(vertsMm), ...
        'faces',     double(faces), ...
        'format',    formatLabel, ...
        'modelName', modelName);

    fprintf('[BoneOctree] Passing surface (%d vertices, %d faces) to octree (depth %d)...\n', ...
        size(meshStruct.vertices, 1), size(meshStruct.faces, 1), cfg.targetDepth);

    [results, tree, metrics] = octree(meshStruct, cfg.targetDepth, cfg.octreeOptions);
end

function [boneMask, voxelSpacingMm, modelName, formatLabel] = ...
    loadNiftiBoneVolume(niftiFilePath, cfg)
%LOADNIFTIBONEVOLUME Loads a NIfTI CT volume, extracts spacing, and segments bone.
    arguments
        niftiFilePath (1,1) string
        cfg (1,1) struct
    end

    if ~isfile(niftiFilePath)
        error('BoneOctree:FileNotFound', ...
            'NIfTI file not found: %s', niftiFilePath);
    end

    fprintf('[BoneOctree] Loading NIfTI volume: %s\n', niftiFilePath);
    volRaw = niftiread(niftiFilePath);
    info   = niftiinfo(niftiFilePath);

    if ndims(volRaw) ~= 3
        error('BoneOctree:InvalidVolumeDimensions', ...
            'Expected 3D NIfTI volume, got %dD array.', ndims(volRaw));
    end

    voxelSpacingMm = resolveNiftiSpacingMm(info, cfg.defaultVoxelSpacingMm);

    if islogical(volRaw)
        boneMask = volRaw;
    else
        volFloat = single(volRaw);
        boneMask = volFloat >= single(cfg.niftiBoneThresholdHU);
    end

    [~, baseName, ext] = fileparts(char(niftiFilePath));
    if strcmpi(ext, '.gz')
        [~, baseName] = fileparts(baseName);
    end
    modelName   = baseName;
    formatLabel = 'NIfTI CT Volume';

    fprintf('[BoneOctree] NIfTI size: [%d x %d x %d] | Spacing: [%.4g, %.4g, %.4g] mm | Bone voxels: %d\n', ...
        size(boneMask, 1), size(boneMask, 2), size(boneMask, 3), ...
        voxelSpacingMm(1), voxelSpacingMm(2), voxelSpacingMm(3), nnz(boneMask));
end

function spacingMm = resolveNiftiSpacingMm(info, fallbackSpacing)
%RESOLVENIFTISPACINGMM Extracts physical [dx, dy, dz] spacing in mm from niftiinfo.
    spacingMm = fallbackSpacing;
    if ~isfield(info, 'PixelDimensions') || numel(info.PixelDimensions) < 3
        warning('BoneOctree:MissingPixelDimensions', ...
            'NIfTI PixelDimensions unavailable; using fallback [%.3g, %.3g, %.3g] mm.', ...
            fallbackSpacing(1), fallbackSpacing(2), fallbackSpacing(3));
        return;
    end

    px = double(info.PixelDimensions(1:3));
    if ~all(isfinite(px) & px > 0)
        warning('BoneOctree:InvalidPixelDimensions', ...
            'Invalid NIfTI PixelDimensions; using fallback [%.3g, %.3g, %.3g] mm.', ...
            fallbackSpacing(1), fallbackSpacing(2), fallbackSpacing(3));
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

function [boneMask, voxelSpacingMm, modelName, formatLabel] = ...
    loadTifStackBoneVolume(tifFolderPath, tifInfoPath, cfg)
%LOADTIFSTACKBONEVOLUME Loads sorted .tif micro-CT slices and optional .info/.xtekct.
    arguments
        tifFolderPath (1,1) string
        tifInfoPath (1,1) string
        cfg (1,1) struct
    end

    if ~isfolder(tifFolderPath)
        error('BoneOctree:FolderNotFound', ...
            'TIF stack folder not found: %s', tifFolderPath);
    end

    tifEntries = [dir(fullfile(tifFolderPath, '*.tif')); ...
                  dir(fullfile(tifFolderPath, '*.tiff'))];
    if isempty(tifEntries)
        error('BoneOctree:NoTifSlices', ...
            'No .tif or .tiff files found in folder: %s', tifFolderPath);
    end

    sliceNames = sortSliceFilenames({tifEntries.name}');
    nSlices = numel(sliceNames);

    firstSlice = imread(fullfile(tifFolderPath, sliceNames{1}));
    if ~ismatrix(firstSlice)
        warning('BoneOctree:MultiChannelSlice', ...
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
            error('BoneOctree:InconsistentSliceSize', ...
                'Slice %s dimensions [%d x %d] do not match [%d x %d].', ...
                sliceNames{idx}, size(sliceImg, 1), size(sliceImg, 2), nRows, nCols);
        end
        volRaw(:, :, idx) = sliceImg;
    end

    resolvedInfoPath = resolveMicroCtInfoFile(tifFolderPath, tifInfoPath);
    voxelSpacingMm = parseMicroCtVoxelSpacing(resolvedInfoPath, cfg.defaultVoxelSpacingMm);

    boneMask = segmentTifVolume(volRaw, cfg);

    [~, folderName] = fileparts(char(tifFolderPath));
    if isempty(folderName)
        folderName = 'MicroCT_TIF_Stack';
    end
    modelName   = folderName;
    formatLabel = 'Micro-CT TIF Stack';

    fprintf('[BoneOctree] TIF stack: [%d x %d x %d] | Spacing: [%.4g, %.4g, %.4g] mm | Bone voxels: %d\n', ...
        size(boneMask, 1), size(boneMask, 2), size(boneMask, 3), ...
        voxelSpacingMm(1), voxelSpacingMm(2), voxelSpacingMm(3), nnz(boneMask));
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
            warning('BoneOctree:InfoFileNotFound', ...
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
        warning('BoneOctree:NoMicroCtMetadata', ...
            'No .info/.xtekct metadata found; using fallback [%.3g, %.3g, %.3g] mm.', ...
            fallbackSpacing(1), fallbackSpacing(2), fallbackSpacing(3));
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
        warning('BoneOctree:SpacingParseFailed', ...
            'Could not parse voxel spacing from %s; using fallback [%.3g, %.3g, %.3g] mm.', ...
            infoPath, fallbackSpacing(1), fallbackSpacing(2), fallbackSpacing(3));
        return;
    end

    if isMicrons
        spacingMm = spacingMm * 1e-3;
    end
end

function boneMask = segmentTifVolume(volRaw, cfg)
%SEGMENTTIFVOLUME Segments bone mask via label filtering, threshold, or Otsu.
    if ~isempty(cfg.tifTargetLabels)
        targetVals = cast(cfg.tifTargetLabels, 'like', volRaw);
        boneMask = ismember(volRaw, targetVals);
        return;
    end

    if islogical(volRaw)
        boneMask = volRaw;
        return;
    end

    if ~isempty(cfg.tifIntensityThreshold)
        boneMask = volRaw >= cast(cfg.tifIntensityThreshold, 'like', volRaw);
        return;
    end

    % Auto-detect binary mask vs grayscale CT volume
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

function [vertsMm, faces] = extractBoneSurfaceMesh(boneMask, voxelSpacingMm, cfg)
%EXTRACTBONESURFACEMESH Crops, downsamples, smooths, extracts, and scales mesh.
    arguments
        boneMask (:,:,:) logical
        voxelSpacingMm (1,3) double {mustBePositive, mustBeFinite}
        cfg (1,1) struct
    end

    % 1. Optional tight bounding-box crop
    if cfg.enableCrop
        [rIdx, cIdx, sIdx] = ind2sub(size(boneMask), find(boneMask));
        pad = max(0, round(cfg.roiPaddingVoxels));
        rRange = max(1, min(rIdx) - pad):min(size(boneMask, 1), max(rIdx) + pad);
        cRange = max(1, min(cIdx) - pad):min(size(boneMask, 2), max(cIdx) + pad);
        sRange = max(1, min(sIdx) - pad):min(size(boneMask, 3), max(sIdx) + pad);
        boneMask = boneMask(rRange, cRange, sRange);
    end

    % 2. Optional stride downsampling (preserving physical dimensions)
    ds = max(1, round(cfg.downsampleFactor));
    if ds > 1
        boneMask = boneMask(1:ds:end, 1:ds:end, 1:ds:end);
        voxelSpacingMm = voxelSpacingMm * ds;
    end

    % 3. Zero-pad all 6 outer boundaries by 1 voxel so boundary cuts close cleanly
    [nR, nC, nS] = size(boneMask);
    paddedVol = zeros(nR + 2, nC + 2, nS + 2, 'single');
    paddedVol(2:(nR + 1), 2:(nC + 1), 2:(nS + 1)) = single(boneMask);

    % 4. Optional light 3D smoothing before isosurface extraction
    if cfg.enableSmoothing
        scalarVol = smooth3(paddedVol, 'box', 3);
    else
        scalarVol = paddedVol;
    end

    fv = isosurface(scalarVol, 0.5);
    if isempty(fv.vertices) || isempty(fv.faces)
        error('BoneOctree:EmptyIsosurface', ...
            'Isosurface extraction produced an empty mesh.');
    end

    % 5. Optional surface simplification
    if cfg.maxSurfaceFaces > 0 && size(fv.faces, 1) > cfg.maxSurfaceFaces
        fprintf('[BoneOctree] Reducing surface mesh from %d to %d faces...\n', ...
            size(fv.faces, 1), cfg.maxSurfaceFaces);
        fv = reducepatch(fv, cfg.maxSurfaceFaces);
        if isempty(fv.vertices) || isempty(fv.faces)
            error('BoneOctree:EmptyReducedMesh', ...
                'Mesh became empty after reducepatch simplification.');
        end
    end

    % 6. Scale voxel coordinates to physical millimeters (X=col, Y=row, Z=slice)
    vertsMm = (fv.vertices - 1.0) .* voxelSpacingMm;
    faces   = fv.faces;
end
