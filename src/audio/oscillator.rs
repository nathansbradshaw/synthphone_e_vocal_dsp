pub struct Oscillator {
    pub freq: f32,
    sample_rate: f32,
    phase: f32,
    waveform: Waveform,
}

#[derive(Copy, Clone)]
pub enum Waveform {
    Sine,
    Saw,
    Square,
    Triangle,
}

impl Oscillator {
    pub fn new(freq: f32, sample_rate: f32, waveform: Waveform) -> Self {
        Self { freq, sample_rate, phase: 0.0, waveform }
    }

    pub fn set_waveform(&mut self, waveform: Waveform) {
        self.waveform = waveform;
    }

    pub fn set_freq(&mut self, freq: f32) {
        self.freq = freq;
    }

    /// Add a phase-locked ramp to sparse vocoder carriers before mixing notes.
    /// Even harmonics cannot be recovered by boosting empty FFT bins.
    #[inline(never)]
    pub fn next_carrier(&mut self) -> f32 {
        let value = self.next_value();
        match self.waveform {
            Waveform::Triangle | Waveform::Sine => value * 0.7 + 0.3 * (1.0 - 2.0 * self.phase),
            _ => value,
        }
    }

    #[inline(never)]
    pub fn next_value(&mut self) -> f32 {
        let phase_inc = self.freq / self.sample_rate;
        self.phase += phase_inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }

        match self.waveform {
            Waveform::Sine => libm::sinf(2.0 * core::f32::consts::PI * self.phase),
            Waveform::Saw => 2.0 * self.phase - 1.0,
            Waveform::Square => {
                if self.phase < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            Waveform::Triangle => 4.0 * (self.phase - 0.5).abs() - 1.0,
        }
    }
}
