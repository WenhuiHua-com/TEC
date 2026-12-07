function replay_dgdr(transmitted, recordings, output)
% Replay encoded DGDR tokens over the paper's NOF1 SNR grid.
% transmitted is tx.mat from "python -m test.evaluate watermark encode".
tx = load(transmitted, 'image', 'label', 'tokens', 'encode_s');
image = double(tx.image(:));
label = double(tx.label(:));
n = numel(image);
assert(n > 0 && all(diff(image) > 0) && all(image >= 0 & image < 1000 & image == fix(image)));
assert(isequal(label, floor(image/50)), 'Unexpected ImageNet class order.');
assert(isequal(size(tx.tokens), [n 256]) && isa(tx.tokens,'uint16'));
assert(numel(tx.encode_s) == n && all(isfinite(tx.encode_s(:)) & tx.encode_s(:) >= 0));
assert(~isfile(output), 'Choose a new output path.');

dbs = -6:3:21;
numSnr = numel(dbs);
image_id = repelem(image, numSnr);
snr_dB = repmat(dbs(:), n, 1);
label = repelem(label, numSnr);
encode_s = repelem(tx.encode_s(:), numSnr);
rx_tokens = zeros(n*numSnr, 256, 'uint16');
visible = false(n*numSnr, 256);
locked = false(n*numSnr, 1);
modem_s = zeros(n*numSnr, 1);
air_s = zeros(n*numSnr, 1);
records = 8 + mod(image + floor(image/50), 10);
offsets = round(.22 + 1.25 * mod(197*image + 83, 1009) / 1009, 5);

link = watermark_ofdm(recordings);
[~, order] = sort(records);
for index = order(:).'
    i = image(index);
    record = records(index);
    observation = link.capture(record, offsets(index), tx.tokens(index,:));
    seed = 880102 + 1009*i + 74 + 19*record;
    lead = 1850 + mod(97*i, 1300);
    for k = 1:numSnr
        row = (index-1)*numSnr + k;
        [rx_tokens(row,:), visible(row,:), locked(row), rx] = ...
            link.receive(observation, dbs(k), seed, lead);
        modem_s(row) = observation.txSeconds + rx;
        air_s(row) = observation.airSeconds;
    end
end
save(output, 'image_id', 'label', 'snr_dB', 'rx_tokens', 'visible', ...
     'locked', 'air_s', 'encode_s', 'modem_s', '-v7');
fprintf('Replayed %d images across %d SNR points.\n', n, numSnr);
end
