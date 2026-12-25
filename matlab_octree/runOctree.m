function [results, tree, metrics] = runOctree(cadInput, targetDepth, options)
%RUNOCTREE Guided model selection followed by the full octree pipeline.
%
%   [RESULTS, TREE, METRICS] = RUNOCTREE() runs OCTREE on the newest model in
%   the staging folder "<folder of OCTREE.M>/input". When that folder holds no
%   supported model, a modal file-selection dialog opens. Cancelling the dialog
%   raises RUNOCTREE:NOMODELSELECTED instead of silently analysing a test solid.
%
%   [RESULTS, TREE, METRICS] = RUNOCTREE(CADINPUT) skips discovery and uses an
%   explicit model: STEP/STP/STL file, NIfTI volume, micro-CT TIFF slice
%   folder, or in-memory mesh struct (.vertices, .faces).
%
%   [RESULTS, TREE, METRICS] = RUNOCTREE(CADINPUT, DEPTH) sets the octree depth
%   (1..10; default 8, i.e. a 256^3 equivalent grid, up to 1024^3 at depth 10).
%
%   [RESULTS, TREE, METRICS] = RUNOCTREE(CADINPUT, DEPTH, OPTIONS) forwards an
%   OCTREE option struct. OPTIONS.inputDir selects the staging folder and
%   OPTIONS.allowProceduralFallback stays false unless the caller sets it.
%
%   Inputs:
%       cadInput    - Model path, TIFF-stack folder, mesh struct, or "" for
%                     automatic discovery plus interactive fallback.
%       targetDepth - Octree depth (1..10) or power-of-2 grid resolution.
%       options     - Configuration struct forwarded to OCTREE.
%
%   Outputs:
%       results, tree, metrics - Identical to the OCTREE outputs.
%
%   Example:
%       runOctree();                                  % pick a model interactively
%       runOctree("D:/scans/femur.nii", 7);           % explicit CT volume
%       opts = struct('visualize', false, 'verbose', false);
%       res  = runOctree("D:/cad/impeller.step", 6, opts);
%
%   See also OCTREE, FINDOCTREEMODEL.

    arguments
        cadInput {mustBeModelInput} = ""
        targetDepth double {mustBeScalarOrEmpty} = []
        options struct {mustBeScalarOrEmpty} = struct()
    end

    if isempty(options)
        options = struct();
    end
    if isfield(options, 'inputDir') && ~isempty(options.inputDir)
        options.inputDir = string(options.inputDir);
    else
        options.inputDir = stagingFolder();
    end
    if ~isfield(options, 'allowProceduralFallback')
        options.allowProceduralFallback = false;
    end

    if isEmptyInput(cadInput)
        if ~isfolder(options.inputDir)
            mkdir(options.inputDir);
            fprintf('[Input] Created staging folder: %s\n', options.inputDir);
        end
        cadInput = findOctreeModel(options.inputDir, true);
        if isEmptyInput(cadInput)
            cadInput = promptForModel(options.inputDir);
        end
    elseif isTextScalar(cadInput) && isfolder(cadInput) && ~hasTifSlices(cadInput)
        cadInput = selectModelFromFolder(cadInput);
    end

    [results, tree, metrics] = octree(cadInput, targetDepth, options);
end

function tf = hasTifSlices(folderPath)
%HASTIFSLICES True when the folder holds at least one .tif/.tiff slice.
    slices = [dir(fullfile(folderPath, '*.tif')); dir(fullfile(folderPath, '*.tiff'))];
    tf = ~isempty(slices);
end

function modelPath = selectModelFromFolder(folderPath)
%SELECTMODELFROMFOLDER Resolves a model inside a plain (non-TIFF) folder.
    modelPath = findOctreeModel(string(folderPath), true);
    if isEmptyInput(modelPath)
        error('runOctree:NoModelInFolder', ...
            ['No supported model found in "%s". Supported entries: *.step, *.stp, ' ...
             '*.stl, *.nii, *.nii.gz, or a sub-folder of .tif/.tiff slices.'], ...
            char(folderPath));
    end
end

function selectedPath = promptForModel(inputDir)
%PROMPTFORMMODEL Opens a modal file dialog restricted to supported formats.
    fprintf('[Input] No model found in "%s".\n', inputDir);
    fprintf('[Input] Drop a .step/.stp/.stl/.nii/.nii.gz file or a TIFF-stack folder there, ');
    fprintf('or pick one now.\n');

    filters = { ...
        '*.step;*.stp;*.stl;*.nii;*.nii.gz', ...
        'CAD and CT models (*.step, *.stp, *.stl, *.nii, *.nii.gz)'; ...
        '*.step;*.stp',                       'STEP solids (*.step, *.stp)'; ...
        '*.stl',                              'STL meshes (*.stl)'; ...
        '*.nii;*.nii.gz',                     'NIfTI volumes (*.nii, *.nii.gz)'; ...
        '*.*',                                'All files (*.*)'};

    [fileName, folderName] = uigetfile(filters, 'Select a CAD or CT model', char(inputDir));
    if isequal(fileName, 0) || isequal(folderName, 0)
        error('runOctree:NoModelSelected', ...
            ['No model selected. Place a supported model in "%s" or call ' ...
             'runOctree with an explicit path.'], string(inputDir));
    end

    selectedPath = string(fullfile(folderName, fileName));

    % Selecting any slice of a micro-CT stack means "use the whole folder".
    lowerName = lower(selectedPath);
    if endsWith(lowerName, ".tif") || endsWith(lowerName, ".tiff")
        selectedPath = string(folderName);
    end
end

function inputDir = stagingFolder()
%STAGINGFOLDER Default folder scanned for user-supplied models.
    thisFile = mfilename('fullpath');
    if isempty(thisFile)
        baseDir = pwd;
    else
        baseDir = fileparts(thisFile);
    end
    inputDir = string(fullfile(baseDir, 'input'));
end

function tf = isEmptyInput(cadInput)
%ISEMPTYINPUT True for empty, blank, or missing text input.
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

function tf = isTextScalar(x)
%ISTEXTSCALAR True for a char row or a string scalar.
    tf = (ischar(x) && isrow(x)) || (isstring(x) && isscalar(x));
end

function mustBeModelInput(x)
%MUSTBEMODELINPUT Validates a model path, TIFF folder, mesh struct, or empty.
    if isempty(x)
        return;
    end

    isText = (ischar(x) && isrow(x)) || (isstring(x) && isscalar(x));
    isMesh = isstruct(x) && isscalar(x) && ...
             isfield(x, 'vertices') && isfield(x, 'faces');

    if ~(isText || isMesh)
        error('runOctree:InvalidModelInput', ...
            'cadInput must be a path, a TIFF-stack folder, a mesh struct, or empty.');
    end
end
