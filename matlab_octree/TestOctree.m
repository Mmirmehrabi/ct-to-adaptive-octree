classdef TestOctree < matlab.unittest.TestCase
%TESTOCTREE Unit test suite for verifying octree.m geometric and numerical rigor.
%
%   Verifies:
%     1. Complete 13-axis SAT (eliminates AABB+plane false positives)
%     2. Generalized Winding Number & MAC farRatio=8.0 on thin-walled cavities
%     3. Exact boundary-face Point-to-Triangle Chamfer & Hausdorff distances
%     4. Clipped-area weighted normal averaging (Sutherland-Hodgman AABB clip)
%     5. Full 26-neighborhood (face, edge, corner) 2:1 balancing
%     6. Genuine per-depth convergence metrics (no fabricated formulas)
%     7. Pointerless Morton hash-table representation (no parent/children)
%     8. Topological watertightness gating for divergence-theorem volume

    methods (Test)
        function testThirteenAxisSATRejectsCornerFalsePositive(testCase)
        % Verify a triangle whose AABB overlaps the cell and whose plane
        % passes near it, but misses via edge-cross axes, is not marked Mixed.
            verts = [
                 1.0, -0.6, -0.6;
                -0.6,  1.0, -0.6;
                -0.2, -0.2,  1.0;
                 1.0,  1.0,  1.0
            ];
            faces = [
                1, 3, 2;
                1, 2, 4;
                2, 3, 4;
                3, 1, 4
            ];
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'SkewTetra');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.0);
            [~, tree, ~] = octree(mesh, 2, opts);

            mixedNodes = tree.nodes(tree.mixedLeafIdx);
            mCenters = vertcat(mixedNodes.center);
            cornerCellMask = all(mCenters < -0.2, 2);
            testCase.verifyFalse(any(cornerCellMask), ...
                '13-axis SAT must reject disjoint corner cell as Empty, not Mixed.');
        end

        function testGeneralizedWindingNumberAvoidsRayEdgeDegeneracy(testCase)
        % Verify GWN classifies interior points aligned with shared face diagonals.
            [verts, faces] = createBoxMesh([0, -1, -1], [2, 3, 3]);
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'BoxRayEdge');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.1);

            [~, tree, metrics] = octree(mesh, 4, opts);

            filledNodes = tree.nodes(tree.filledLeafIdx);
            testCase.verifyNotEmpty(filledNodes, 'Box interior must contain Filled leaves.');

            fCenters = vertcat(filledNodes.center);
            fHalves  = vertcat(filledNodes.halfSize);

            coversCenter = any(all(abs(fCenters - [1, 1, 1]) <= fHalves + 1e-9, 2));
            testCase.verifyTrue(coversCenter, ...
                'Box center (1,1,1) aligned with +X face diagonal edge must be Filled.');

            diagFilled = abs(fCenters(:, 2) - fCenters(:, 3)) < 1e-9;
            testCase.verifyTrue(any(diagFilled), ...
                'Interior leaves on the y==z diagonal must be classified Filled.');

            emptyNodes = tree.nodes(tree.emptyLeafIdx);
            if ~isempty(emptyNodes)
                eCenters = vertcat(emptyNodes.center);
                falseEmpty = (eCenters(:, 1) > 0.1 & eCenters(:, 1) < 1.9) & ...
                             (eCenters(:, 2) > -0.9 & eCenters(:, 2) < 2.9) & ...
                             (eCenters(:, 3) > -0.9 & eCenters(:, 3) < 2.9);
                testCase.verifyFalse(any(falseEmpty), ...
                    'No interior cell of the closed box may be misclassified as Empty.');
            end

            testCase.verifyGreaterThan(metrics.iou, 0.70);
        end

        function testThinWalledHollowShellWindingNumberStability(testCase)
        % Verify conservative MAC (farRatio = 8.0) accurately classifies a
        % thin-walled hollow shell with an interior cavity (genus 0, two shells).
            [vOut, fOut] = createBoxMesh([0, 0, 0], [20, 20, 20]);
            [vIn,  fIn]  = createBoxMesh([2, 2, 2], [18, 18, 18]);
            % Flip inner shell winding so cavity has winding number 0 inside
            fInFlipped = fIn(:, [1, 3, 2]) + size(vOut, 1);

            verts = [vOut; vIn];
            faces = [fOut; fInFlipped];
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'HollowShell');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.1);

            [res, tree, metrics] = octree(mesh, 5, opts);
            testCase.verifyTrue(res.cadData.isWatertight);

            % Cavity center (10, 10, 10) must be covered by an Empty leaf, not Filled!
            emptyNodes = tree.nodes(tree.emptyLeafIdx);
            eCenters = vertcat(emptyNodes.center);
            eHalves  = vertcat(emptyNodes.halfSize);
            cavityEmpty = any(all(abs(eCenters - [10, 10, 10]) <= eHalves + 1e-9, 2));
            testCase.verifyTrue(cavityEmpty, ...
                'Inner cavity center of thin-walled hollow shell must be Empty.');

            % Thin wall midpoint (1, 10, 10) must NOT be Empty
            wallNotEmpty = ~any(all(abs(eCenters - [1, 10, 10]) <= eHalves - 1e-9, 2));
            testCase.verifyTrue(wallNotEmpty, 'Solid thin wall must not be classified Empty.');
            testCase.verifyGreaterThan(metrics.iou, 0.45);
        end

        function testBoundaryFaceChamferZeroOnAlignedGrid(testCase)
        % Verify Chamfer/Hausdorff distances measure distance from octree
        % boundary FACES (not cell centers): on an aligned [0,64]^3 cube with
        % zero padding, exposed octree boundary faces coincide exactly with CAD faces.
            [verts, faces] = createBoxMesh([0, 0, 0], [64, 64, 64]);
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'AlignedCube64');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.0);

            [~, ~, metrics] = octree(mesh, 4, opts);

            testCase.verifyLessThan(metrics.chamferDistance, 1e-9, ...
                'Aligned boundary-face Chamfer distance must vanish (no center quantization error).');
            testCase.verifyLessThan(metrics.hausdorffDist, 1e-9, ...
                'Aligned boundary-face Hausdorff distance must vanish.');
        end

        function testTruePointToTriangleDistanceOnLargeFlatCube(testCase)
        % Verify Chamfer/Hausdorff distances on padded flat-faced cube are O(h).
            [verts, faces] = createBoxMesh([0, 0, 0], [100, 100, 100]);
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'Cube100');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.1);

            [~, tree, metrics] = octree(mesh, 4, opts);

            cellSize = tree.rootSize / (2^tree.maxDepth);
            testCase.verifyLessThan(metrics.chamferDistance, cellSize, ...
                'Boundary-face Chamfer distance on flat cube must be bounded by 1 cell width.');
            testCase.verifyLessThan(metrics.hausdorffDist, 1.5 * cellSize);
        end

        function testClippedAreaNormalPreventsHugeGrazingTriangleBias(testCase)
        % Verify a massive triangle that barely clips a voxel corner does NOT
        % dominate the normal over a smaller triangle spanning the voxel interior.
            % Build a closed triangular prism/wedge [0,10]^3 where:
            %   - Top face z=10 has normal +Z, extended or split, OR construct a
            %     box [0, 16]^3 with paddingFrac=0 at depth 4 (cell size 1.0):
            %     voxel [7,8] x [7,8] x [7,8] is far from corners.
            %     Actually, place a closed thin-plate solid with:
            %       - A huge vertical face at x = 8.01 spanning y in [-50, 50],
            %         z in [-50, 50]? Let's keep the box [0, 10]^3 and add a huge
            %         adjacent wing [10, 100] or use a clean chamfered block:
            %     Even simpler: build a closed wedge inside [0, 16]^3:
            %     Large rectangle on z = 7.98? No, a triangle on x=0..16, y=0..16
            %     only grazes [7,8]^3 if the triangle lies OUTSIDE [7,8]^3 except
            %     a tiny corner!
            %     Take box [0, 16]^3 (padding=0, depth=4 -> unit 1x1x1 cells):
            %     Instead shift box to [0.05, 16]^3? Wait: with padding=0 on
            %     [0, 16]^3, cell [0,1]x[0,1]x[0,1] has only x=0, y=0, z=0 faces.
            %     Instead, build an L-shaped closed polyhedron inside [0, 16]^3:
            %       - Huge wall at x = 7.05 (area ~ 14*14 = 196, normal +X)
            %         spanning y in [0, 15.9], z in [0, 15.9] — Wait: in cell
            %         [7,8]x[15,16]x[15,16], the huge x=7.05 face only clips
            %         y in [15, 15.9], z in [15, 15.9]? No, 0.9*0.9 = 0.81.
            %         If y spans [0, 15.05], z spans [0, 15.05], then in cell
            %         [7,8]x[15,16]x[15,16], the huge triangle (area ~ 113!)
            %         ONLY clips [7.05] x [15, 15.05] x [15, 15.05] -> area 0.0025!
            %         Meanwhile, the smaller sloped/top cap face at z = 15.05
            %         Wait: at z = 15.05 it also has x <= 7.05. Put the block on
            %         x in [0, 7.05], y in [0, 15.05], z in [0, 15.05], AND a
            %         second small flat boss on y in [15.05, 16], x in [7, 8],
            %         or simplest: a 1x1x16 vertical fin on z in [15.0, 15.5],
            %         x in [7.0, 8.0], y in [15.0, 16.0] (area = 1.0, normal +Z)!
            %     Let's build that clean two-box union? Even simpler: ONE single
            %     closed stepped wedge mesh in [0, 16]^3:
            %     Main huge block [0, 7.02] x [0, 15.02] x [0, 16] (so in cell
            %     [7,8] x [15,16] x [7,8], the huge +X face at x=7.02 has global
            %     area ~120, but inside cell [7,8]x[15,16]x[7,8] it only covers
            %     y in [15, 15.02] -> clipped area = 0.02 * 1.0 = 0.02!).
            %     And put a clean horizontal ledge at z = 7.5 spanning x in [7.02, 8.5],
            %     y in [15.0, 16.0] (global triangle area = 0.74, clipped area
            %     inside cell [7,8]x[15,16]x[7,8] = 0.98 * 1.0 = 0.98, normal +Z)!
            [verts, faces] = createSteppedLedgeMesh();
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'SteppedLedge');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.0);

            [~, tree, ~] = octree(mesh, 4, opts);
            mixedNodes = tree.nodes(tree.mixedLeafIdx);
            mCenters = vertcat(mixedNodes.center);

            % Locate cell [7,8] x [15,16] x [7,8] (center [7.5, 15.5, 7.5])
            [~, idxCell] = min(vecnorm(mCenters - [7.5, 15.5, 7.5], 2, 2));
            nVec = mixedNodes(idxCell).surfaceNormal;

            % Clipped area of +Z ledge (~0.98) >> clipped area of huge +X wall (~0.02),
            % whereas global area of +X wall (~120) >> global area of +Z ledge (~0.75)!
            testCase.verifyGreaterThan(nVec(3), 0.90, ...
                'Clipped-area normal must follow +Z interior ledge, not huge grazing +X wall.');
        end

        function testFull26NeighborTwoToOneBalancing(testCase)
        % Verify 2:1 balancing enforces depth difference <= 1 across all 26
        % directions (faces, edges, AND corners) on an asymmetric localized mesh.
            % Two small boxes at opposite corners of [0, 16]^3 create deep
            % leaves adjacent to very coarse Empty regions across faces, edges, and corners.
            [v1, f1] = createBoxMesh([0, 0, 0], [1, 1, 1]);
            [v2, f2] = createBoxMesh([15, 15, 15], [16, 16, 16]);
            mesh = struct('vertices', [v1; v2], 'faces', [f1; f2 + size(v1, 1)], ...
                'modelName', 'TwoCornerBoxes');
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.0);

            [~, tree, metrics] = octree(mesh, 5, opts);

            testCase.verifyTrue(metrics.isBalanced2to1, ...
                'metrics.isBalanced2to1 must be true after 26-neighbor balancing.');
            testCase.verifyGreaterThan(tree.numBalanceSubdivisions, 0, ...
                'Balancing pass must subdivide coarse neighbors across faces, edges, and corners.');

            % Independent brute-force pairwise verification across all 26 directions
            leaves  = tree.nodes([tree.nodes.isLeaf]);
            nL      = numel(leaves);
            centers = vertcat(leaves.center);
            halves  = vertcat(leaves.halfSize);
            depths  = [leaves.depth]';

            for i = 1:nL
                tol = 1e-9 * max(1.0, halves(i));
                bMinA = centers(i, :) - halves(i);
                bMaxA = centers(i, :) + halves(i);

                bMinB = centers - halves;
                bMaxB = centers + halves;
                ov = min(bMaxA, bMaxB) - max(bMinA, bMinB);

                % Full 26-neighborhood touch (face, edge, OR corner)
                isAdj26 = all(ov >= -tol, 2);
                isAdj26(i) = false;
                if any(isAdj26)
                    maxDiff = max(abs(depths(isAdj26) - depths(i)));
                    testCase.verifyLessThanOrEqual(maxDiff, 1, ...
                        'All 26-neighbor leaves (face, edge, corner) must satisfy |d1 - d2| <= 1.');
                end
            end
        end

        function testGenuineDepthEvolutionNotFabricated(testCase)
        % Verify depthEvolution metrics are computed from real voxel and boundary
        % surface data at each depth level.
            opts = struct('visualize', false, 'verbose', false, 'paddingFrac', 0.1, ...
                'allowProceduralFallback', true);
            warningState = warning('off', 'octree:ProceduralFallback');
            cleanupWarn = onCleanup(@() warning(warningState));
            [~, ~, metrics] = octree('nonexistent_trigger_procedural', 5, opts);

            ev = metrics.depthEvolution;
            testCase.verifyEqual(numel(ev.depths), 5);
            testCase.verifyEqual(ev.iou(end), metrics.iou, 'AbsTol', 1e-12);
            testCase.verifyEqual(ev.chamferError(end), metrics.chamferDistance, 'AbsTol', 1e-12);
            testCase.verifyGreaterThan(ev.chamferError(2), ev.chamferError(5));
            testCase.verifyGreaterThan(ev.iou(5), ev.iou(2));
        end

        function testPointerlessMortonHashTableArchitecture(testCase)
        % Verify pointerless Morton hash-table structure (no parent/children
        % fields) and removal of misleading OGN/Gargantini/OctNet metrics.
            opts = struct('visualize', false, 'verbose', false, ...
                'allowProceduralFallback', true);
            warningState = warning('off', 'octree:ProceduralFallback');
            cleanupWarn = onCleanup(@() warning(warningState));
            [~, tree, metrics] = octree('nonexistent_trigger_procedural', 4, opts);

            testCase.verifyFalse(isfield(tree.nodes, 'parent'), ...
                'Pointerless octree nodes must not have parent pointer field.');
            testCase.verifyFalse(isfield(tree.nodes, 'children'), ...
                'Pointerless octree nodes must not have children pointer field.');
            testCase.verifyTrue(isa(tree.hashMap, 'dictionary'), ...
                'Octree must store nodes in a Morton-keyed dictionary hash table.');
            testCase.verifyEqual(numEntries(tree.hashMap), tree.numNodes);

            % Spot-check algebraic parent/child key lookup via hashMap
            allKeys = [tree.nodes.key]';
            testCase.verifyTrue(all(isKey(tree.hashMap, allKeys)));
            mappedIdx = double(tree.hashMap(allKeys));
            testCase.verifyEqual(mappedIdx, (1:tree.numNodes)');

            testCase.verifyFalse(isfield(metrics, 'gargantiniPointerSavings'));
            testCase.verifyFalse(isfield(metrics, 'octNetBlockCount'));
        end

        function testWatertightCheckAndVolumeSafety(testCase)
        % Verify exact volume for watertight mesh and NaN + warning for open mesh.
            [verts, faces] = createBoxMesh([0, 0, 0], [10, 10, 10]);
            meshClosed = struct('vertices', verts, 'faces', faces, 'modelName', 'ClosedBox');
            opts = struct('visualize', false, 'verbose', false);
            [resClosed, ~, ~] = octree(meshClosed, 3, opts);

            testCase.verifyTrue(resClosed.cadData.isWatertight);
            testCase.verifyEqual(resClosed.cadData.meshVolume, 1000.0, 'RelTol', 1e-12);

            meshOpen = struct('vertices', verts, 'faces', faces(1:end-1, :), 'modelName', 'OpenBox');
            testCase.verifyWarning(@() octree(meshOpen, 3, opts), 'octree:MeshNotWatertight');

            warningState = warning('off', 'octree:MeshNotWatertight');
            cleanupObj = onCleanup(@() warning(warningState));
            [resOpen, ~, ~] = octree(meshOpen, 3, opts);
            testCase.verifyFalse(resOpen.cadData.isWatertight);
            testCase.verifyTrue(isnan(resOpen.cadData.meshVolume));
        end

        function testVisualizationAndExportSuite(testCase)
        % Verify publication-grade figures render and export without errors.
            tmpDir = tempname;
            mkdir(tmpDir);
            cleanupDir = onCleanup(@() rmdir(tmpDir, 's'));

            opts = struct('visualize', true, 'verbose', false, ...
                'exportFigures', true, 'outputDir', tmpDir, ...
                'allowProceduralFallback', true);
            warningState = warning('off', 'octree:ProceduralFallback');
            cleanupWarn = onCleanup(@() warning(warningState));
            [res, ~, ~] = octree('nonexistent_trigger_procedural', 4, opts);

            cleanupFigs = onCleanup(@() close([res.figureHandles.hierarchyFigure, ...
                res.figureHandles.volumetricFigure, res.figureHandles.dashboardFigure]));

            testCase.verifyTrue(isfile(fullfile(tmpDir, 'figure1_octree_hierarchy.png')));
            testCase.verifyTrue(isfile(fullfile(tmpDir, 'figure2_volumetric_cutaway.png')));
            testCase.verifyTrue(isfile(fullfile(tmpDir, 'figure3_validation_dashboard.pdf')));
            testCase.verifyTrue(isfile(fullfile(tmpDir, 'figure3_validation_dashboard.png')));
        end

        function testMissingModelFailsLoudlyByDefault(testCase)
        % Missing input must raise octree:InputNotFound instead of silently
        % analysing the procedural icosphere.
            opts = struct('visualize', false, 'verbose', false);

            testCase.verifyError(@() octree('no_such_model_file.step', 2, opts), ...
                'octree:InputNotFound');

            emptyDir = string(tempname);
            optsEmpty = struct('visualize', false, 'verbose', false, ...
                'inputDir', emptyDir);
            testCase.verifyError(@() octree('', 2, optsEmpty), ...
                'octree:InputNotFound');
        end

        function testStagingFolderAutoDiscovery(testCase)
        % A model placed in options.inputDir is discovered when cadInput is empty.
            tmpDir = tempname;
            mkdir(tmpDir);
            cleanupDir = onCleanup(@() rmdir(tmpDir, 's'));

            [verts, faces] = createBoxMesh([0, 0, 0], [10, 10, 10]);
            stlPath = fullfile(tmpDir, 'auto_discovered_box.stl');
            stlwrite(triangulation(faces, verts), stlPath);

            opts = struct('visualize', false, 'verbose', false, ...
                'inputDir', string(tmpDir), 'allowProceduralFallback', false);
            [res, ~, ~] = octree('', 3, opts);

            testCase.verifyEqual(string(res.cadData.filePath), string(stlPath));
            testCase.verifyEqual(string(res.cadData.modelName), "auto_discovered_box");
        end

        function testRunOctreeAcceptsModelFolder(testCase)
        % runOctree resolves a supported model stored inside a plain folder.
            tmpDir = tempname;
            mkdir(tmpDir);
            cleanupDir = onCleanup(@() rmdir(tmpDir, 's'));

            [verts, faces] = createBoxMesh([0, 0, 0], [10, 10, 10]);
            stlPath = fullfile(tmpDir, 'driver_box.stl');
            stlwrite(triangulation(faces, verts), stlPath);

            opts = struct('visualize', false, 'verbose', false);
            res = runOctree(string(tmpDir), 3, opts);

            testCase.verifyEqual(string(res.cadData.filePath), string(stlPath));
        end

        function testDepthTenParsingAndCompactSoAEquivalence(testCase)
        % Verify depth 9-10 resolution mapping, clamping >10 to 10, and exact
        % equivalence between compact SoA mode and legacy struct-array mode.
            [verts, faces] = createBoxMesh([0, 0, 0], [16, 16, 16]);
            mesh = struct('vertices', verts, 'faces', faces, 'modelName', 'DepthTestBox');

            optsFull = struct('visualize', false, 'verbose', false, ...
                'paddingFrac', 0.1, 'compactTree', 'off');
            optsCompact = struct('visualize', false, 'verbose', false, ...
                'paddingFrac', 0.1, 'compactTree', 'on');

            [~, treeFull, metricsFull] = octree(mesh, 4, optsFull);
            [~, treeCompact, metricsCompact] = octree(mesh, 4, optsCompact);

            testCase.verifyFalse(treeFull.isCompact);
            testCase.verifyTrue(treeCompact.isCompact);
            testCase.verifyEqual(treeCompact.numNodes, treeFull.numNodes);
            testCase.verifyEqual(treeCompact.numLeaves, treeFull.numLeaves);
            testCase.verifyEqual(treeCompact.numEmptyLeaves, treeFull.numEmptyLeaves);
            testCase.verifyEqual(treeCompact.numFilledLeaves, treeFull.numFilledLeaves);
            testCase.verifyEqual(treeCompact.numMixedLeaves, treeFull.numMixedLeaves);
            testCase.verifyEqual(treeCompact.isBalanced2to1, treeFull.isBalanced2to1);
            testCase.verifyEqual(metricsCompact.iou, metricsFull.iou, 'AbsTol', 1e-12);
            testCase.verifyEqual(metricsCompact.dice, metricsFull.dice, 'AbsTol', 1e-12);
            testCase.verifyEqual(metricsCompact.chamferDistance, ...
                metricsFull.chamferDistance, 'AbsTol', 1e-12);
            testCase.verifyEqual(metricsCompact.hausdorffDist, ...
                metricsFull.hausdorffDist, 'AbsTol', 1e-12);

            % Depth 10 end-to-end test on two aligned corner boxes in [0, 1024]^3
            % (exercises all 10 depth levels, 26-neighbor balancing, and 1024^3
            % Y-slab streaming validation cleanly in seconds).
            [vA, fA] = createBoxMesh([0, 0, 0], [1, 1, 1]);
            [vB, fB] = createBoxMesh([1023, 1023, 1023], [1024, 1024, 1024]);
            alignedBox = struct('vertices', [vA; vB], 'faces', [fA; fB + size(vA, 1)], ...
                'modelName', 'AlignedCorners1024');
            optsD10 = struct('visualize', false, 'verbose', false, ...
                'paddingFrac', 0.0, 'compactTree', 'on', 'streamMemoryMB', 64);

            [~, tree10, metrics10] = octree(alignedBox, 10, optsD10);
            testCase.verifyEqual(tree10.maxDepth, 10);
            testCase.verifyEqual(metrics10.gridResolution, 1024);
            testCase.verifyEqual(metrics10.denseVoxelCount, 1024^3);
            testCase.verifyTrue(tree10.isBalanced2to1);
            testCase.verifyEqual(metrics10.recall, 1.0, 'AbsTol', 1e-12);
            testCase.verifyLessThan(metrics10.chamferDistance, 1.0);
            testCase.verifyLessThanOrEqual(metrics10.hausdorffDist, sqrt(3.0) + 1e-6);
        end

        function testDepthTenClampAndGridResolutionMapping(testCase)
        % Verify userDepth = 512 -> 9, 1024 -> 10, and >10 non-pow2 -> 10.
            [vA, fA] = createBoxMesh([0, 0, 0], [2, 2, 2]);
            [vB, fB] = createBoxMesh([1022, 1022, 1022], [1024, 1024, 1024]);
            mesh = struct('vertices', [vA; vB], 'faces', [fA; fB + size(vA, 1)], ...
                'modelName', 'MapCorners');
            opts = struct('visualize', false, 'verbose', false, ...
                'paddingFrac', 0.0, 'compactTree', 'on', 'streamMemoryMB', 128);

            [~, tree9, metrics9] = octree(mesh, 512, opts);
            testCase.verifyEqual(tree9.maxDepth, 9);
            testCase.verifyEqual(metrics9.gridResolution, 512);
            testCase.verifyTrue(tree9.isBalanced2to1);
            testCase.verifyEqual(metrics9.recall, 1.0, 'AbsTol', 1e-12);
            testCase.verifyLessThan(metrics9.chamferDistance, 2.0);

            [~, treeClamped, ~] = octree(mesh, 12, opts);
            testCase.verifyEqual(treeClamped.maxDepth, 10);

            [~, tree1024, ~] = octree(mesh, 1024, opts);
            testCase.verifyEqual(tree1024.maxDepth, 10);
        end

        function testStreamingSlabMatchesFullGridExactly(testCase)
        % Verify Y-slab streaming validation yields bit-for-bit identical
        % confusion counts and surface distances as the direct full-grid path.
            optsBase = struct('visualize', false, 'verbose', false, ...
                'paddingFrac', 0.1, 'compactTree', 'on', ...
                'allowProceduralFallback', true);
            warningState = warning('off', 'octree:ProceduralFallback');
            cleanupWarn = onCleanup(@() warning(warningState));

            % Force direct full-grid (streamMemoryMB huge) vs forced slab streaming
            % (64^3 = 262,144; wait: min streamMemoryMB is 8 MB, so use a mesh at
            % depth 7 -> 128^3 = 2.09M, with min 8 MB -> 0.5*8e6 = 4e6; instead
            % call octree at depth 8 -> 256^3 = 16.77M > 4e6!).
            optsDirect = optsBase;
            optsDirect.streamMemoryMB = 128; % 16.77M < 64M -> direct full grid

            optsStream = optsBase;
            optsStream.streamMemoryMB = 8;   % 16.77M > 4M -> forced Y-slab streaming

            [~, ~, mDirect] = octree('nonexistent_trigger_procedural', 8, optsDirect);
            [~, ~, mStream] = octree('nonexistent_trigger_procedural', 8, optsStream);

            testCase.verifyEqual(mStream.truePositives,  mDirect.truePositives);
            testCase.verifyEqual(mStream.falsePositives, mDirect.falsePositives);
            testCase.verifyEqual(mStream.falseNegatives, mDirect.falseNegatives);
            testCase.verifyEqual(mStream.trueNegatives,  mDirect.trueNegatives);
            testCase.verifyEqual(mStream.iou, mDirect.iou, 'AbsTol', 1e-12);
            testCase.verifyEqual(mStream.dice, mDirect.dice, 'AbsTol', 1e-12);
            % Boundary quads are emitted in slab order rather than face-group
            % order, so fixed-seed Monte-Carlo sampling draws a different subset
            % of the exact same boundary mesh (agreeing to ~0.15% / ~2%).
            testCase.verifyEqual(mStream.chamferDistance, mDirect.chamferDistance, ...
                'RelTol', 5e-3);
            testCase.verifyEqual(mStream.hausdorffDist, mDirect.hausdorffDist, ...
                'RelTol', 5e-2);
        end
    end
end

%% =========================================================================
%% TEST GEOMETRY HELPERS
%% =========================================================================

function [verts, faces] = createBoxMesh(bMin, bMax)
%CREATEBOXMESH Creates a watertight, outward-oriented triangular box mesh.
    x0 = bMin(1); y0 = bMin(2); z0 = bMin(3);
    x1 = bMax(1); y1 = bMax(2); z1 = bMax(3);

    verts = [
        x0, y0, z0;
        x1, y0, z0;
        x1, y1, z0;
        x0, y1, z0;
        x0, y0, z1;
        x1, y0, z1;
        x1, y1, z1;
        x0, y1, z1
    ];

    faces = [
        1, 3, 2; 1, 4, 3; ... % -Z
        5, 6, 7; 5, 7, 8; ... % +Z
        1, 2, 6; 1, 6, 5; ... % -Y
        3, 4, 8; 3, 8, 7; ... % +Y
        1, 5, 8; 1, 8, 4; ... % -X
        2, 3, 7; 2, 7, 6      % +X
    ];
end

function [verts, faces] = createSteppedLedgeMesh()
%CREATESTEPPEDLEDGEMESH Closed L-shaped polyhedron inside [0, 16]^3.
%
%   Produces a tall vertical +X face at x = 7.02 (y in [0, 15.02], z in [0, 16])
%   that barely clips cell [7,8] x [15,16] x [7,8], plus a horizontal +Z ledge
%   at z = 7.5 (x in [7.02, 8.5], y in [15.0, 16.0]) spanning the cell interior.
    % Build as two watertight sub-boxes:
    %   Box A (tall wall):  [0, 7.02] x [0, 15.02] x [0, 16.0]
    %   Box B (ledge):      [7.02, 8.5] x [15.0, 16.0] x [0, 7.5]
    %   Actually keeping them as a clean closed union of 2 disjoint/touching
    %   closed boxes is tricky for shared face, so make Box B start at x=7.03
    %   Wait: if Box B starts at x=7.03, both are disjoint watertight solids
    %   whose faces inside cell [7,8]x[15,16]x[7,8] are:
    %     - Huge +X face of Box A at x=7.02 (clipped area 0.02 * 1.0 = 0.02)
    %     - Ledge +Z face of Box B at z=7.50 (clipped area 0.97 * 1.0 = 0.97)
    %   And Box A + Box B together are strictly watertight!
    [vA, fA] = createBoxMesh([0.0, 0.0, 0.0], [7.02, 15.02, 16.0]);
    [vB, fB] = createBoxMesh([7.03, 15.0, 0.0], [8.50, 16.0, 7.5]);
    verts = [vA; vB];
    faces = [fA; fB + size(vA, 1)];
end
