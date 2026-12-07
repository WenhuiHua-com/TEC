function link = watermark_ofdm(recordings)
% Single-frame 3.2-kb/s QPSK OFDM over measured Watermark NOF1 soundings.
fb = 16000;
fs = 48000;
fc = 14000;
fftSize = 1024;
cp = 256;
band = (-224:31)';
active = mod(band, fftSize) + 1;
chirpLength = 640;
symbolBits = 256;
payloadBits = 2560;
generator = RandStream('mt19937ar', 'Seed', 6194);
pilot = (0:2:254)' + randi(generator, 2, 128, 1);
data = setdiff((1:256)', pilot);
pilots = exp(1i * (pi/4 + pi/2 * randi(generator, [0 3], 128, 550)));
scrambler = rand(generator, 256, 550) < .5;
t = (0:chirpLength-1)' / fb;
chirp = exp(2i*pi*(-3600*t + 7200/(2*.04)*t.^2)) .* tukeywin(chirpLength, .15);

% Estimate the delay profile from a disjoint sounding.
training = load(fullfile(recordings, 'NOF1_003.mat'), 'h');
pdp = zeros(fftSize, 1);
lag = (0:size(training.h, 2)-1)';
for row = 1:4:size(training.h, 1)
    power = abs(training.h(row, :).').^2;
    [~, peak] = max(power);
    bins = mod(lag - (peak - 1) + 16, fftSize) + 1;
    pdp = pdp + accumarray(bins, power / max(sum(power), eps), [fftSize 1]);
end
pdp = pdp / sum(pdp);
correlation = fft(pdp);
pp = correlation(mod(band(pilot) - band(pilot).', fftSize) + 1);
dp = correlation(mod(band(data) - band(pilot).', fftSize) + 1);
regularized = pp + .06 * eye(numel(pilot));
wiener = dp / regularized;
pilotFit = pp / regularized;

recordNumber = 0;
response = [];
width = 0;
interpolation = [];
up = 1;
down = 1;
dopplerFilter = [];
noisePower = 0;
link = struct('capture', @capture, 'receive', @receive);

function channel(record)
    if recordNumber == record
        return;
    end
    trace = load(fullfile(recordings, sprintf('NOF1_%03d.mat', record)));
    assert(trace.fs_tau == fb && trace.fc == fc, 'Expected Watermark NOF1 data.');
    width = size(trace.h, 2);
    assert(abs(trace.fs_t * width - fb) < 1e-6, 'Unexpected NOF1 tap interval.');
    response = fft(trace.h, 2*width, 2).';
    interpolation = (0:width-1)' / width;
    [up, down] = rat(1 / (1 - trace.V0 / 1500));
    [~, dopplerFilter] = resample(zeros(49, 1), up, down);

    % Reference-band noise calibration uses eight independent probing frames.
    probeRng = RandStream('mt19937ar', 'Seed', 77123);
    noisePower = 0;
    for offset = linspace(.4, 28, 8)
        bytes = uint8(randi(probeRng, [0 255], 320, 1));
        tx = waveform(flat_bits(probe_words(bytes), 8));
        [~, power] = playback(tx, offset);
        noisePower = noisePower + power / 8;
    end
    assert(noisePower > 0 && isfinite(noisePower), 'Invalid reference-band power.');
    recordNumber = record;
end

function captureInfo = capture(record, offset, tokenIds)
    assert(numel(tokenIds) == 256 && all(tokenIds(:) >= 0 & tokenIds(:) < 1024));
    channel(record);
    timer = tic;
    tx = waveform(flat_bits(uint16(tokenIds), 10));
    txSeconds = toc(timer);
    airSeconds = numel(tx) / fs;
    assert(abs(airSeconds - .88) < 1e-10);
    captureInfo = struct('samples', playback(tx, offset), 'noisePower', noisePower, ...
        'airSeconds', airSeconds, 'txSeconds', txSeconds);
end

function [ids, keep, locked, rxSeconds] = receive(captureInfo, snr, seed, lead)
    noiseRng = RandStream('mt19937ar', 'Seed', seed);
    iq = [zeros(lead,1); captureInfo.samples; zeros(1500,1)];
    samples = randn(noiseRng, 2, numel(iq));
    iq = iq + sqrt(captureInfo.noisePower * 10^(-snr/10)) * ...
        (samples(1,:) + 1i*samples(2,:)).';

    timer = tic;
    [llr, locked] = demodulate(iq);
    llr = reshape(llr, 10, 256);
    % The ten-bit confidence threshold is fixed by the separate pilot.
    keep = (min(abs(llr), [], 1) >= .23400744795799255) & locked;
    ids = uint16(2.^(9:-1:0) * double(llr < 0));
    rxSeconds = toc(timer);
end

function tx = waveform(bits)
    blocks = ceil(numel(bits) / symbolBits);
    blockBits = false(symbolBits, blocks);
    blockBits(1:numel(bits)) = bits;
    z = xor(blockBits, scrambler(:, 1:blocks));
    symbols = zeros(fftSize, blocks);
    symbols(active(pilot), :) = pilots(:, 1:blocks);
    symbols(active(data), :) = ((1 - 2*double(z(1:2:end, :))) + ...
        1i*(1 - 2*double(z(2:2:end, :)))) / sqrt(2);
    frame = ifft(symbols, [], 1) * fftSize / sqrt(numel(pilot) + numel(data));
    frame = [frame(end-cp+1:end, :); frame];
    baseband = resample([chirp; chirp; frame(:)], 3, 1);
    t0 = (0:numel(baseband)-1)' / fs;
    tx = sqrt(2) * real(baseband .* exp(2i*pi*fc*t0));
end

function [iq, power] = playback(tx, offset)
    guard = 32;
    start = round(offset * fb);
    signal = [zeros(3*guard,1); tx; zeros(3*(width+guard),1)];
    t0 = (0:numel(signal)-1)' / fs;
    baseband = resample(signal .* exp(-2i*pi*fc*t0), 1, 3);

    lead = mod(start, width);
    first = floor(start / width) + 1;
    x = [zeros(lead,1); baseband(:)];
    blocks = ceil(numel(x) / width);
    assert(first + blocks <= size(response, 2), 'NOF1 recording exhausted.');
    x(end+1:blocks*width) = 0;
    x = reshape(x, width, blocks);
    spectrum = fft([[zeros(width,1), x(:,1:end-1)]; x], [], 1);
    previous = ifft(spectrum .* response(:, first:first+blocks-1), [], 1);
    following = ifft(spectrum .* response(:, first+1:first+blocks), [], 1);
    y = (1 - interpolation) .* previous(width+1:end, :) + ...
        interpolation .* following(width+1:end, :);
    y = resample(reshape(y(lead+1:lead+numel(baseband)), [], 1), 3, 1);
    t1 = (0:numel(y)-1)' / fs;
    y = resample(real(y .* exp(2i*pi*fc*t1)), up, down, dopplerFilter);
    t2 = (0:numel(y)-1)' / fs;
    iq = resample(2*y .* exp(-2i*pi*fc*t2), 1, 3);
    if nargout > 1
        spectrum = fft(iq);
        frequency = (0:numel(iq)-1)' * fb / numel(iq);
        frequency = min(frequency, fb-frequency);
        power = sum(abs(spectrum(frequency < 4000)).^2) / (numel(iq)*numel(tx)/3);
    end
end

function [llr, locked] = demodulate(iq)
    blocks = ceil(payloadBits / symbolBits);
    sampleCount = (fftSize + cp) * blocks;
    prefix = iq(1:min(numel(iq), round(.42 * fb)));
    matched = fftfilt(flipud(conj(chirp)), prefix);
    energy = filter(ones(chirpLength,1), 1, abs(prefix).^2);
    corr = abs(matched).^2 ./ max(sum(abs(chirp).^2) * energy, eps);
    repeated = sqrt(corr(1:end-chirpLength) .* corr(chirpLength+1:end));
    repeated(1:chirpLength-1) = 0;
    [peak, pos] = max(repeated);
    drift = angle(matched(pos+chirpLength) * conj(matched(pos))) ...
        / (2*pi*chirpLength/fb);
    begin = pos + chirpLength + 1 - 16;
    samples = (0:sampleCount-1)' / (1 + drift/fc);
    locked = peak > .04 && begin >= 1 && begin + ceil(samples(end)) + 1 <= numel(iq);
    llr = zeros(payloadBits, 1, 'single');
    if ~locked
        return;
    end
    corrected = interp1(iq, begin + samples, 'linear') .* exp(-2i*pi*drift*samples/fb);
    frames = reshape(corrected, fftSize+cp, blocks);
    spectrum = fft(frames(cp+(1:fftSize), :), [], 1);
    tones = spectrum(active, :);
    observed = tones(pilot, :) .* conj(pilots(:, 1:blocks));
    estimate = wiener * observed;
    residual = (observed - pilotFit*observed) ./ max(.005, real(1-diag(pilotFit)));
    variance = max(mean(abs(residual).^2,1), 1e-10*mean(abs(observed).^2,1)+eps);
    soft = conj(estimate) .* tones(data, :) ./ variance;
    bits = zeros(symbolBits, blocks);
    bits(1:2:end, :) = real(soft);
    bits(2:2:end, :) = imag(soft);
    bits = bits .* (1 - 2*double(scrambler(:,1:blocks)));
    llr = reshape(single(bits(1:payloadBits)), [], 1);
end
end

function words = probe_words(bytes)
% CRC-24 applies only to the independent noise-calibration probes.
data = reshape(bytes, 20, []);
state = zeros(1, size(data,2), 'uint32');
for row = 1:size(data,1)
    state = bitxor(state, bitshift(uint32(data(row,:)),16));
    for bit = 1:8
        high = bitget(state,24) ~= 0;
        state = bitand(bitshift(state,1), uint32(16777215));
        state(high) = bitxor(state(high), uint32(hex2dec('800063')));
    end
end
words = [data; uint8(bitshift(state,-16)); ...
    uint8(bitand(bitshift(state,-8),255)); uint8(bitand(state,255))];
end

function bits = flat_bits(values, width)
bits = false(width,numel(values));
for column = 1:width
    bits(column,:) = bitget(values(:).', width+1-column) ~= 0;
end
bits = bits(:);
end
