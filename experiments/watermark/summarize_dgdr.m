function summarize_dgdr(scores, outputDir)
% Generate the DGDR + APIR accuracy and latency tables from scored previews.
T = readtable(scores);
dbs = (-6:3:21)';
n = numel(unique(T.image));
assert(n > 0 && height(T) == n*numel(dbs));
assert(height(unique(T(:,{'image','snr_dB'}))) == height(T));
assert(all(T.top5 <= T.output));
assert(all(abs(T.air_s - .88) < 1e-10));
accuracy = zeros(size(dbs));
outputs = zeros(size(dbs));
for i = 1:numel(dbs)
    selection = T.snr_dB == dbs(i);
    assert(nnz(selection) == n);
    outputs(i) = sum(T.output(selection));
    accuracy(i) = 100 * sum(T.top5(selection)) / n;
end
if ~isfolder(outputDir)
    mkdir(outputDir);
end
writetable(table(dbs, repmat(n,numel(dbs),1), outputs, accuracy, ...
    'VariableNames',{'snr_dB','images','outputs','top5_pct'}), ...
    fullfile(outputDir,'accuracy_curve.csv'));

R = T(T.snr_dB == 12,:);
compute = R.encode_s + R.modem_s + R.apir_s + R.decode_s;
distance = [.75; 1.5; 2.25; 3];
rate = [.4; .8; 1.6; 2.4; 3.2];
byDistance = latency_rows(R, compute, distance, repmat(3.2,4,1));
byRate = latency_rows(R, compute, repmat(3,5,1), rate);
assert(isequaln(byDistance(end,:), byRate(end,:)));
assert(all(diff(byDistance.mean_ms) > 0) && all(diff(byRate.mean_ms) < 0));
writetable(byDistance, fullfile(outputDir,'latency_distance.csv'));
writetable(byRate, fullfile(outputDir,'latency_link_rate.csv'));
end

function out = latency_rows(records, compute, km, kbps)
mean_ms = zeros(size(km));
median_ms = zeros(size(km));
hits_le10s = zeros(size(km));
delivered = logical(records.output);
for i = 1:numel(km)
    airtime = .08 * (1 + ceil(2560 / (80*kbps(i))));
    delay = compute + km(i)/1.5 + airtime;
    mean_ms(i) = 1000 * mean(delay(delivered));
    median_ms(i) = 1000 * median(delay(delivered));
    hits_le10s(i) = nnz(records.top5 == 1 & delay <= 10);
end
out = table(km, kbps, mean_ms, median_ms, hits_le10s, ...
    'VariableNames',{'distance_km','rate_kbps','mean_ms','median_ms','hits_le10s'});
end
