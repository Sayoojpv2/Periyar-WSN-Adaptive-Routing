function [T, info] = load_periyar_2024(cfg)
% LOAD_PERIYAR_2024 Verified single-sheet monthly water-quality records.
    hash = file_sha256(cfg.workbook);
    assert(strcmp(hash,cfg.workbookSHA256), '2024 workbook SHA-256 does not match the pinned input.');
    sheet = "Periyar_2024_All_Data";
    assert(isequal(sheetnames(cfg.workbook),sheet), 'Unexpected workbook sheet names.');
    cells = readcell(cfg.workbook, 'Sheet',sheet, 'Range','A1:N3296');
    names = ["Month","Sampling date","Month number","Node ID","Node code","Sampling point", ...
        "Parameter","Unit","Result (numeric)","Result status","Source text / qualifier", ...
        "Original workbook","Date issue","Google Maps search"];
    header = find(asText(cells(:,1)) == "Month");
    assert(isscalar(header) && isequal(asText(cells(header,:)),names), 'Invalid measurement table header.');
    rows = cells(header+1:end,:);
    records = find(asText(rows(:,1)) ~= "");
    rows = rows(records, :);
    T = table();
    T.WorksheetRow = header+records;
    T.Month = asText(rows(:,1));
    T.MonthNumber = str2double(asText(rows(:,3)));
    T.NodeID = str2double(asText(rows(:,4)));
    T.NodeCode = asText(rows(:,5));
    T.Station = asText(rows(:,6));
    T.Parameter = asText(rows(:,7));
    T.Unit = asText(rows(:,8));
    T.OriginalValue = rows(:,9);
    T.OriginalStatus = asText(rows(:,10));
    T.SourceQualifier = asText(rows(:,11));
    T.OriginalWorkbook = asText(rows(:,12));
    T.DateIssue = asText(rows(:,13));
    T.OriginalSamplingDate = rows(:,2);

    assert(height(T) == 3276 && numel(unique(T.Parameter)) == 31 ...
        && ~any(strcmpi(T.Parameter, 'Temperature')), 'Unexpected dataset record or parameter count.');
    assert(all(ismember(T.MonthNumber,1:12)) && numel(unique(T.MonthNumber)) == 12 ...
        && all(T.Month == compose("2024-%02d",T.MonthNumber)), 'Invalid or incomplete month identifiers.');
    assert(all(ismember(T.NodeID,cfg.sensingNodes)) && numel(unique(T.NodeID)) == cfg.numNodes ...
        && all(T.NodeCode == reshape(cfg.stationCodes(T.NodeID),[],1)), 'Invalid node roster mapping.');
    keys = T(:,{'MonthNumber','NodeID','Parameter'});
    assert(height(unique(keys)) == height(T), 'Duplicate month/node/parameter key.');

    sourceDate = asText(T.OriginalSamplingDate);
    october = T.MonthNumber == 10;
    assert(nnz(october) == 264 && all(T.DateIssue(october) == "Source date conflicts with month"), ...
        'October date conflict metadata changed.');
    T.SamplingDate = NaT(height(T),1);
    useDate = ~october & sourceDate ~= "";
    T.SamplingDate(useDate) = datetime(sourceDate(useDate), 'InputFormat','yyyy-MM-dd');
    assert(all(year(T.SamplingDate(useDate)) == 2024 & ...
        month(T.SamplingDate(useDate)) == T.MonthNumber(useDate)), 'A sampling date disagrees with its month.');
    numbers = str2double(asText(T.OriginalValue));
    [T.Value,T.Status] = normalize_water_quality_results(numbers,T.OriginalStatus,T.SourceQualifier);

    info = struct('sha256',hash,'sheet',sheet,'measurementHeaderRow',header, ...
        'records',height(T),'parameterCount',numel(unique(T.Parameter)), ...
        'octoberConflictRows',nnz(october));
end

function values = asText(cells)
    values = strings(size(cells));
    for i = 1:numel(cells)
        item = cells{i};
        if ischar(item) || (isstring(item) && isscalar(item) && ~ismissing(item))
            values(i) = strtrim(string(item));
        elseif isnumeric(item) && isscalar(item) && isfinite(item)
            values(i) = compose("%.17g", item);
        elseif isdatetime(item) && ~isnat(item)
            values(i) = string(item,'yyyy-MM-dd');
        end
    end
end
