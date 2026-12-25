function [modelPath, candidatePaths] = findOctreeModel(inputDir, verbose)
%FINDOCTREEMODEL Newest supported CAD/CT model inside a staging folder.
%
%   MODELPATH = FINDOCTREEMODEL(INPUTDIR) returns the full path of the most
%   recently modified supported model stored in INPUTDIR, or "" when the
%   folder does not exist or holds no supported model.
%
%   Supported entries:
%       Files       : *.step, *.stp, *.stl, *.nii, *.nii.gz
%       Sub-folders : any immediate sub-folder containing *.tif / *.tiff
%                     micro-CT slices (optional .info / .xtekct metadata)
%
%   Syntax:
%       MODELPATH = FINDOCTREEMODEL(INPUTDIR)
%       MODELPATH = FINDOCTREEMODEL(INPUTDIR, VERBOSE)
%       [MODELPATH, CANDIDATEPATHS] = FINDOCTREEMODEL(...)
%
%   Inputs:
%       inputDir - Folder scanned for models (char row or string scalar).
%       verbose  - Logical flag, report the selection when several models
%                  exist (default: false).
%
%   Outputs:
%       modelPath      - Selected model path (string scalar, "" if none).
%       candidatePaths - Every supported entry in INPUTDIR (N-by-1 string),
%                        in directory order.
%
%   Side Effects:
%       None: the folder is only read. Selection is by modification time,
%       which makes repeated runs deterministic for an unchanged folder.
%
%   Example:
%       modelPath = findOctreeModel(fullfile(pwd, "input"), true);
%
%   See also OCTREE, RUNOCTREE.

    arguments
        inputDir (1,1) string
        verbose (1,1) logical = false
    end

    modelPath      = "";
    candidatePaths = strings(0, 1);

    if ~isfolder(inputDir)
        return;
    end

    listing = dir(inputDir);
    if isempty(listing)
        return;
    end

    isSubFolder   = [listing.isdir];
    fileEntries   = listing(~isSubFolder);
    folderEntries = listing(isSubFolder);

    [fileNames, fileDates] = collectFileEntries(fileEntries);
    lowerNames = lower(fileNames);
    keepFile = endsWith(lowerNames, ".step") | endsWith(lowerNames, ".stp") | ...
               endsWith(lowerNames, ".stl")  | endsWith(lowerNames, ".nii") | ...
               endsWith(lowerNames, ".nii.gz");

    [folderNames, folderDates, keepFolder] = collectTifFolders(folderEntries, inputDir);

    allPaths = [fullfile(inputDir, fileNames); fullfile(inputDir, folderNames)];
    allDates = [fileDates; folderDates];
    allKeep  = [keepFile; keepFolder];

    candidatePaths = allPaths(allKeep);
    if isempty(candidatePaths)
        return;
    end

    candidateDates = allDates(allKeep);
    [~, newestIdx] = max(candidateDates);
    modelPath = candidatePaths(newestIdx);

    if verbose && numel(candidatePaths) > 1
        fprintf('[Input] %d candidate models in "%s"; using the most recent: %s\n', ...
            numel(candidatePaths), inputDir, modelPath);
    end
end

function [fileNames, fileDates] = collectFileEntries(fileEntries)
%COLLECTFILEENTRIES Names and modification dates of plain files in a folder.
    if isempty(fileEntries)
        fileNames = strings(0, 1);
        fileDates = zeros(0, 1);
        return;
    end

    fileNames = string({fileEntries.name}');
    fileDates = reshape([fileEntries.datenum], numel(fileEntries), 1);
end

function [folderNames, folderDates, keepFolder] = collectTifFolders(folderEntries, rootDir)
%COLLECTTIFFOLDERS Sub-folders that contain at least one .tif/.tiff slice.
    folderEntries = folderEntries(~ismember(string({folderEntries.name}'), [".", ".."]));

    nFolders    = numel(folderEntries);
    folderNames = strings(nFolders, 1);
    folderDates = zeros(nFolders, 1);
    keepFolder  = false(nFolders, 1);

    for idx = 1:nFolders
        folderNames(idx) = string(folderEntries(idx).name);
        folderPath = fullfile(rootDir, folderNames(idx));
        slices = [dir(fullfile(folderPath, '*.tif')); ...
                  dir(fullfile(folderPath, '*.tiff'))];
        if ~isempty(slices)
            keepFolder(idx)  = true;
            folderDates(idx) = max([slices.datenum]);
        end
    end
end
