function [values, status] = normalize_water_quality_results(numbers, originalStatus, qualifier)
% NORMALIZE_WATER_QUALITY_RESULTS Preserve measured zero and label BDL substitution.
    originalStatus = lower(strtrim(originalStatus));
    qualifier = lower(strtrim(qualifier));
    finite = isfinite(numbers);
    status = repmat("invalid", size(numbers));
    unavailable = originalStatus == "instrument unavailable" | ...
        matches(qualifier, ["*","**","***"]);
    bdl = originalStatus == "below detection limit" | qualifier == "bdl";
    measured = originalStatus == "measured" & finite & ~unavailable & ~bdl;
    missing = ~finite & (originalStatus == "blank" | originalStatus == "" | ...
        (strlength(originalStatus) == 1 & originalStatus ~= ""));
    status(unavailable | missing) = "missing";
    status(bdl & ~finite & ~unavailable & originalStatus ~= "measured") = "BDL";
    status(measured) = "measured";
    values = nan(size(numbers));
    values(status == "BDL") = 0;
    values(measured) = numbers(measured);
end
