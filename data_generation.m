clear; clc;

% -------------------------
% Load real data (MATPOWER)
% -------------------------
mpc = loadcase('case33bw');
R_data = mpc.branch(:,3);
X_data = mpc.branch(:,4);

% empirical G/B = -R/X
GB_data = R_data ./ X_data;

% -------------------------
% Fixed parameters
% -------------------------
V1 = 1.0; V2 = 1.0; V3 = 1.0;

B12 = 1.0; B23 = 1.0; B13 = 1.0;

H1 = 3.0; H2 = 3.0; H3 = 3.0;
d1 = 1.0; d2 = 1.0; d3 = 1.0;
ohm_R = 100*pi;

% Grid for delta
d12_vec = linspace(-pi, pi, 201);
d23_vec = linspace(-pi, pi, 201);
[D12, D23] = meshgrid(d12_vec, d23_vec);

% -------------------------
% Dataset size
% -------------------------
N_samples = 5000;

inputs  = zeros(N_samples, 3);
outputs = zeros(N_samples, 1);

% -------------------------
% A matrix function
% -------------------------
function A = A_of_deltas(eq_d12, eq_d23, a12,a23,a13,...
    alpha12,alpha23,alpha13,H1,H2,H3,d1,d2,d3,ohm_R)

    eq_d13 = eq_d12 + eq_d23;
    A = zeros(6,6);

    A(1,4)=ohm_R; A(2,5)=ohm_R; A(3,6)=ohm_R;

    A(4,1) = a12*cos(eq_d12+alpha12)/(-2*H1) + a13*cos(eq_d13+alpha13)/(-2*H1);
    A(4,2) = a12*cos(eq_d12+alpha12)/( 2*H1);
    A(4,3) = a13*cos(eq_d13+alpha13)/( 2*H1);
    A(4,4) = -d1/(2*H1);

    A(5,1) = a12*cos(-eq_d12+alpha12)/(2*H2);
    A(5,2) = a12*cos(-eq_d12+alpha12)/(-2*H2) + a23*cos(eq_d23+alpha23)/(-2*H2);
    A(5,3) = a23*cos(eq_d23+alpha23)/(2*H2);
    A(5,5) = -d2/(2*H2);

    A(6,1) = a13*cos(-eq_d13+alpha13)/(2*H3);
    A(6,2) = a23*cos(-eq_d23+alpha23)/(2*H3);
    A(6,3) = a13*cos(-eq_d13+alpha13)/(-2*H3) + a23*cos(-eq_d23+alpha23)/(-2*H3);
    A(6,6) = -d3/(2*H3);
end

% -------------------------
% Main loop
% -------------------------
for sample = 1:N_samples
    if mod(sample, 100) == 0 || sample == 1 || sample == N_samples
    fprintf('Sample %d / %d\n', sample, N_samples);
    end

    % -------------------------
    % Fit lognormal distribution to data
    pd = fitdist(GB_data(:), 'Lognormal');

    % Sample new values
    G12 = random(pd);
    G23 = random(pd);
    G13 = random(pd);
    % store input
    inputs(sample,:) = [G12, G23, G13];

    % -------------------------
    % 2) Construct admittance
    % -------------------------
    Y12 = G12 + 1j*B12;
    Y23 = G23 + 1j*B23;
    Y13 = G13 + 1j*B13;

    a12 = V1*V2*abs(Y12);
    a23 = V2*V3*abs(Y23);
    a13 = V1*V3*abs(Y13);

    alpha12 = angle(Y12);
    alpha23 = angle(Y23);
    alpha13 = angle(Y13);

    % -------------------------
    % 3) Build feasibility map
    % -------------------------
    RHO = zeros(size(D12));

    for i = 1:numel(D12)
        d12 = D12(i);
        d23 = D23(i);

        A = A_of_deltas(d12,d23,a12,a23,a13,...
            alpha12,alpha23,alpha13,...
            H1,H2,H3,d1,d2,d3,ohm_R);

        eigA = eig(A);
        reals = real(eigA);

        zero_tol = 1e-6;
        num_zero = sum(abs(eigA) < zero_tol);

        if num_zero == 1 && all(reals <= -1e-10 | abs(reals) < zero_tol)
            RHO(i) = 1;
        end
    end

    % -------------------------
    % 4) Detect holes
    % -------------------------
    BW = RHO == 1;

    CC = bwconncomp(BW,4);
    if CC.NumObjects == 0
        outputs(sample) = 0;
        continue;
    end

    numPixels = cellfun(@numel, CC.PixelIdxList);
    [~, idx] = max(numPixels);

    mainRegion = false(size(BW));
    mainRegion(CC.PixelIdxList{idx}) = true;

    mainRegionFilled = imfill(mainRegion,'holes');
    holes = mainRegionFilled & ~mainRegion;

    % -------------------------
    % 5) Label
    % -------------------------
    outputs(sample) = any(holes(:));
end

% -------------------------
% Save dataset
% -------------------------
save('hole_classification_dataset.mat','inputs','outputs');
writematrix(inputs,'inputs.csv');
writematrix(outputs,'labels.csv');

disp('Dataset generation complete!');