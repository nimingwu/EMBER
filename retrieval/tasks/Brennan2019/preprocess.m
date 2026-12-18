% Deterministic replay of Brennan & Hale (2019, PLoS ONE) preprocessing.
%
% Source: alice-eeg-shared-main/preprocessing/timelock_single.m
% The authors' saved proc decisions (trl, impedance bads, ICA unmixing and
% rejected components, first/final rejection picks) are applied verbatim.
%
% Adaptations (input only, no processing change):
%   - raw input is the released FieldTrip raw .mat (variable 'raw') instead
%     of the original .eeg; the authors' saved trl is used directly, so no
%     trigger channel is required.
%   - rejection trialpicks are 1-based row ordinals of the full epoch set
%     (verified against the saved proc files), mapped to rows directly.
%   - electrode template paths point at the pinned FieldTrip template dir.
%
% Benchmark change (the only processing change vs the paper):
%   - the final ft_timelockanalysis low-pass is 100 Hz instead of 40 Hz,
%     per the EEGBench-wide 0.1--100 Hz band.  The paper's 0.1 Hz high-pass,
%     linked-mastoid reference, -0.3..1.0 s word epochs, no baseline
%     correction, artifact rejection and ICA removal are all preserved.
%
% Outputs: author_pipeline_0p1_100/Sxx.mat with 'dat' and 'proc'.

ft_dir = getenv('FIELDTRIP_ROOT');
if isempty(ft_dir), error('Set FIELDTRIP_ROOT'); end
if exist('OCTAVE_VERSION', 'builtin')
    pkg load signal;
end
addpath(ft_dir);
ft_defaults
if exist('OCTAVE_VERSION', 'builtin')
    addpath(fullfile(ft_dir, 'compat', 'matlablt2013b'));
end
template_dir = fullfile(ft_dir, 'template', 'electrode');

raw_dir = getenv('BRENNAN_DATA_ROOT');
if isempty(raw_dir), error('Set BRENNAN_DATA_ROOT'); end
proc_dir = fullfile(raw_dir, 'proc');
dest_dir = getenv('BRENNAN_EXPORT_ROOT');
if isempty(dest_dir)
    error('Set BRENNAN_EXPORT_ROOT');
end
if ~exist(dest_dir, 'dir')
    mkdir(dest_dir);
end

% Published participants (run_single_subject_preprocessing.m `use` list)
use = { 'S01', 'S03', 'S04', 'S05', 'S06', 'S08', 'S10', 'S11', 'S12', ...
        'S13', 'S14', 'S15', 'S16', 'S17', 'S18', 'S19', 'S20', 'S21', ...
        'S22', 'S25', 'S26', 'S34', 'S35', 'S36', 'S37', 'S38', 'S39', ...
        'S40', 'S41', 'S42', 'S44', 'S45', 'S48' };

% Optional subject override for single-subject test runs:
%   octave replay_brennan_0p1_100.m S01
args = {};
if exist('OCTAVE_VERSION', 'builtin'), args = argv(); end
if numel(args) >= 1
    use = args(1);
    fprintf('REPLAY single subject: %s\n', use{1});
end

channels = {'all', '-VEOG', '-AUD', '-Aux5'};

for s = 1:numel(use)
    name = use{s};
    try
        rawstruct  = load(fullfile(raw_dir,  [name '.mat']));
        procstruct = load(fullfile(proc_dir, [name '.mat']));
        dat_raw0 = rawstruct.raw;
        proc = procstruct.proc;

        % author step: linked-mastoid rereference + 0.1 Hz high-pass
        cfg = [];
        cfg.channel     = channels;
        cfg.reref       = 'yes';
        cfg.refchannel  = proc.refchannels;   % linked mastoids
        cfg.implicitref = proc.implicitref;
        cfg.hpfreq      = 0.1;
        cfg.hpfiltord   = 3;
        cfg.hpfilter    = 'yes';
        dat_raw = ft_preprocessing(cfg, dat_raw0);

        % author step: word epochs from the authors' saved trl
        % (trl columns: beg, end, offset, trigger, lag, Order)
        cfg = [];
        cfg.trl = proc.trl;
        dat_all = ft_redefinetrial(cfg, dat_raw);
        n_all = numel(dat_all.trial);

        % author step: drop high-impedance channels
        picks = setdiff(dat_all.label, proc.impedence.bads);
        cfg = [];
        cfg.channel = picks;
        dat_all = ft_selectdata(cfg, dat_all);

        % author step: first-round rejection (saved picks are row ordinals)
        keep_chans = setdiff(proc.rejections.first.chanpicks, proc.impedence.bads);
        if ~isequal(sort(keep_chans), sort(proc.ica.topolabel))
            warning('%s: keep_chans (%d) differ from ICA topolabel (%d)', ...
                    name, numel(keep_chans), numel(proc.ica.topolabel));
        end
        keep_trials = setdiff(proc.rejections.first.trialpicks, proc.rejections.nan_trials);
        cfg = [];
        cfg.trials  = keep_trials;
        cfg.channel = keep_chans;
        dat_rej1 = ft_selectdata(cfg, dat_all);

        % author step: ICA removal with the authors' saved unmixing
        cfg = [];
        cfg.unmixing  = proc.ica.unmixing;
        cfg.topolabel = proc.ica.topolabel;
        comp = ft_componentanalysis(cfg, dat_rej1);
        cfg = [];
        cfg.component = proc.ica.rejcomp;
        dat_ica = ft_rejectcomponent(cfg, comp);
        clear comp

        % author step: final rejection (ordinals -> rows of dat_ica)
        [~, rows] = intersect(keep_trials, proc.rejections.final.trialpicks);
        cfg = [];
        cfg.trials  = rows;
        cfg.channel = proc.rejections.final.chanpicks;
        dat_rej2 = ft_selectdata(cfg, dat_ica);

        proc.rejections.numtrialrej = n_all - numel(dat_rej2.trial);
        proc.rejections.badchans = setdiff(dat_all.label, dat_rej2.label);

        % author step: spline repair of bad channels
        missing = union(proc.impedence.bads, proc.rejections.badchans);
        if ~isempty(missing)
            cfg = [];
            cfg.method   = 'template';
            cfg.channel  = {'all'};
            cfg.elecfile = fullfile(template_dir, 'easycapM10-acti61_elec.sfp');
            cfg.template = fullfile(template_dir, 'easycapM10-acti61_neighb.mat');
            neighbours = ft_prepare_neighbours(cfg);

            cfg = [];
            cfg.method         = 'spline';
            cfg.missingchannel = missing;
            cfg.neighbours     = neighbours;
            cfg.elecfile       = fullfile(template_dir, 'easycapM10-acti61_elec.sfp');
            dat_rej2 = ft_channelrepair(cfg, dat_rej2);
        end

        % benchmark change: final low-pass 100 Hz (paper: 40 Hz)
        cfg = [];
        cfg.preproc.lpfilter = 'yes';
        cfg.preproc.lpfreq = 100;
        cfg.keeptrials = 'yes';
        dat = ft_timelockanalysis(cfg, dat_rej2);

        benchmark_provenance = struct('bandpass', [0.1 100], 'unit', 'uV', ...
            'epoch', [-0.3 1.0], 'baseline', 'none', 'subject', name, ...
            'source', fullfile(raw_dir, [name '.mat']), 'ica', 'author_saved_proc');
        dat = ft_struct2single(dat);
        save(fullfile(dest_dir, [name '.mat']), 'dat', 'proc', 'benchmark_provenance', '-v7');
        fprintf('OK %s trials=%d chans=%d\n', name, size(dat.trial, 1), numel(dat.label));
    catch err
        fprintf('FAIL %s: %s\n', name, err.message);
        rethrow(err);
    end
end
