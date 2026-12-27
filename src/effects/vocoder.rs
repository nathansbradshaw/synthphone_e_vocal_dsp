//! Matched analysis and synthesis band-pass banks for the streaming vocoder.
//! Only the newest hop advances the filters. Window the retained output so
//! the caller can use its normal overlap-add path across mode changes.
use crate::{
    MusicalSettings, VocalEffectsConfig,
    dsp::{Fft1024, FftOps},
};
use core::f32::consts::TAU;
const BANDS: usize = 28;

#[derive(Clone, Copy, Default)]
struct Filter {
    z1: f32,
    z2: f32,
}

#[derive(Clone, Copy)]
struct Coeff {
    b: f32,
    a1: f32,
    a2: f32,
}

impl Coeff {
    fn bandpass(hz: f32, rate: f32) -> Self {
        // Constant peak gain, with bandwidth proportional to channel spacing.
        let w = TAU * hz / rate;
        let cos = libm::cosf(w);
        let alpha = 0.5 * (hz + 460.) * 0.158 * TAU / rate;
        let inv = 1. / (1. + alpha);
        Self { b: alpha * inv, a1: 2. * cos * inv, a2: (alpha - 1.) * inv }
    }

    #[inline(always)]
    fn apply(self, state: &mut Filter, x: f32) -> f32 {
        let bx = self.b * x;
        let y = bx + state.z1;
        state.z1 = state.z2 + self.a1 * y;
        state.z2 = self.a2 * y - bx;
        y
    }
}

#[derive(Clone, Copy, Default)]
struct Channel {
    mic: [Filter; 2],
    synth: [Filter; 2],
    envelope: f32,
    smooth: f32,
}

pub(crate) struct Vocoder {
    channels: [Channel; BANDS],
    history: [f32; 1024],
    rate: f32,
    seed: u32,
}

impl Vocoder {
    pub(crate) const fn new() -> Self {
        let filter = Filter { z1: 0., z2: 0. };
        Self {
            channels: [Channel { mic: [filter; 2], synth: [filter; 2], envelope: 0., smooth: 0. };
                BANDS],
            history: [0.; 1024],
            rate: 0.,
            seed: 1,
        }
    }

    pub(crate) fn reset(&mut self) {
        if self.rate != 0. {
            self.channels.fill(Channel::default());
            self.history.fill(0.);
            self.rate = 0.;
            self.seed = 1;
        }
    }

    #[inline(never)]
    pub(crate) fn process(
        &mut self,
        mic: &[f32; 1024],
        carrier: &[f32; 1024],
        cfg: &VocalEffectsConfig,
        settings: &MusicalSettings,
    ) -> [f32; 1024] {
        let rate = if cfg.sample_rate.is_finite() {
            cfg.sample_rate.clamp(8000., 192000.)
        } else {
            48000.
        };
        if self.rate != rate {
            self.reset();
            self.rate = rate;
        }
        let ratio = match settings.formant {
            1 => settings.formant_male_ratio,
            2 => settings.formant_female_ratio,
            _ => 1.,
        };
        let ratio = if ratio.is_finite() {
            ratio.clamp(0.1, 4.)
        } else {
            1.
        };
        let hop = cfg.hop_size.clamp(1, 1024);
        let start = 1024 - hop;
        self.history.copy_within(hop.., 0);
        self.history[start..].fill(0.);
        // Relative first-difference energy rises for sibilants and bursts.
        // Scale to the reference rate so the threshold tracks speech frequencies.
        let mut energy = 0.;
        let mut edges = 0.;
        for pair in mic[start.saturating_sub(1)..].windows(2) {
            energy += pair[1] * pair[1];
            let delta = pair[1] - pair[0];
            edges += delta * delta;
        }
        let unvoiced = ((edges / (energy + 1e-15) * (rate / 48000.) * (rate / 48000.) - 0.04) * 5.)
            .clamp(0., 1.);
        // A deterministic noise carrier supplies energy for consonants even on
        // a triangle. Never add microphone samples to the wet output.
        let amount = if cfg.vocoder_consonants.is_finite() {
            cfg.vocoder_consonants.clamp(0., 2.)
        } else {
            1.
        };
        let mut output = [0.; 1024];
        let peak = carrier[start..].iter().fold(0f32, |p, &v| p.max(v.abs()));
        for h in &mut output[start..] {
            self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *h = (self.seed as i32 as f32 / 2147483648.) * peak * amount;
        }
        // Geometric spacing above a 460 Hz offset keeps the bass channels
        // broad enough for syllables. Adjacent double bandpasses approach
        // opposite phases at crossover, so alternate synthesis polarity.
        let attack = 450. / rate; // ~2.2 ms
        let release = 103. / rate; // ~9.7 ms
        let mut hz = 110.;
        for (band, ch) in self.channels.iter_mut().enumerate() {
            if hz > rate * 0.45 {
                break;
            }
            let synthesis = Coeff::bandpass(hz, rate);
            let analysis = if ratio == 1. {
                synthesis
            } else {
                // Dynamic clamp's panic formatter costs ~14 KiB on the Seed.
                Coeff::bandpass((hz / ratio).max(40.).min(rate * 0.46), rate)
            };
            // Fixed, capped treble lift retains differences between carriers.
            let gain = (1.45 + hz * 0.0068).min(19.) * if band % 2 == 0 { 1. } else { -1. };
            let breath = ((hz - 2300.) * 0.0005).clamp(0., 1.) * (0.025 + unvoiced * 0.225);
            for i in start..1024 {
                let x = analysis.apply(&mut ch.mic[0], mic[i]);
                let level = analysis.apply(&mut ch.mic[1], x).abs();
                let diff = level - ch.envelope;
                ch.envelope += diff * if diff > 0. { attack } else { release };
                ch.smooth += (ch.envelope - ch.smooth) * attack;
                let c = synthesis.apply(&mut ch.synth[0], carrier[i] + breath * output[i]);
                let y = synthesis.apply(&mut ch.synth[1], c);
                self.history[i] += gain * y * ch.smooth;
            }
            if peak == 0. {
                ch.synth = [Filter::default(); 2];
            }
            // Avoid a long tail of subnormal envelope state in quiet passages.
            if ch.envelope < 1e-20 && ch.smooth < 1e-20 {
                ch.envelope = 0.;
                ch.smooth = 0.;
            }
            hz = (hz + 460.) * 1.116 - 460.;
        }
        let window = Fft1024::get_hann_window();
        let mix = if cfg.vocoder_mix.is_finite() {
            cfg.vocoder_mix.clamp(0., 1.)
        } else {
            1.
        };
        for i in 0..1024 {
            output[i] = (mic[i] * (1. - mix) + self.history[i] * mix) * window[i] * window[i];
        }
        output
    }
}
