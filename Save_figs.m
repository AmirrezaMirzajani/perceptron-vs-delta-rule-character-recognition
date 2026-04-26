%% -------- Export all open figures to EMF + PNG --------
outDir = fullfile(pwd, 'Exported_Figures');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

% Get all open figures and sort by figure number
figs = findall(0, 'Type', 'figure');
figNums = arrayfun(@(f) f.Number, figs);
[~, idx] = sort(figNums);
figs = figs(idx);

for k = 1:numel(figs)
    f = figs(k);

    % Use figure "Name" as filename (fallback to Figure_XX)
    figName = get(f, 'Name');
    if isempty(figName)
        figName = sprintf('Figure_%02d', k);
    end
    % Make it file-system safe
    figName = regexprep(figName, '[^\w\-]', '_');

    % Ensure vector-friendly renderer for EMF
    set(f, 'Renderer', 'painters');

    % --- Save EMF (Windows) ---
    % This creates a Windows Enhanced Metafile (*.emf)
    print(f, fullfile(outDir, [figName '.emf']), '-dmeta');

    % --- Save PNG (high resolution) ---
    print(f, fullfile(outDir, [figName '.png']), '-dpng', '-r300');
end

fprintf('All figures exported to: %s\n', outDir);
