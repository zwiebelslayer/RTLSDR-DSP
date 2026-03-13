import os
import sys
from pylab import *
from rtlsdr import *
from scipy.signal import decimate
from scipy.signal import resample_poly
from scipy.signal import firwin, lfilter
from scipy.io.wavfile import write

# folder containing rtlsdr.dll
dll_path = os.path.join(os.path.dirname(__file__), "rtlsdr")

os.add_dll_directory(dll_path)

SAMPLE_FREQUENCY = 2.048e6
fs = SAMPLE_FREQUENCY
f_SIGNAL = 95_500_000  # here the radio station is
f_CenterFrequ = 95_300_000   # center the sdr to this



def convert_iq_to_complex(buf):
    """
    This is not need the library already converts it to complex samples
    
    :param buf:
    :return:
    """
    arr = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    arr = (arr - 127.5) / 127.5
    i = arr[0::2]
    q = arr[1::2]

    return i + 1j * q


def mix_to_baseband(buf, f_shift, _fs):
    n = np.arange(len(buf))
    lo = np.exp(-1j * 2*np.pi * f_shift * n / _fs)
    return buf * lo

def lowpass_filter(samples, cutoff_hz, _fs, num_taps=129):
    """
    Lowpass filter to actually get the radio station signal
    :param samples:
    :param cutoff_hz:
    :param fs:
    :param num_taps:
    :return:
    """
    taps = firwin(num_taps, cutoff_hz, fs=_fs)
    filtered = lfilter(taps, 1.0, samples)
    return filtered, taps



def fm_demod(iq):
    """
    demod the singal to actually get the fucking audio
    """
    return np.angle(iq[1:] * np.conj(iq[:-1]))


def lowpass_audio(audio, _fs, cutoff=15000, taps=129):
    """
    to filter the audio signal a bit more, it only has up to 48kHz...
    :param audio:
    :param fs:
    :param cutoff:
    :param taps:
    :return:
    """
    coeff = firwin(taps, cutoff, fs=_fs)
    return lfilter(coeff, 1.0, audio)



def de_emphasis(audio, fs, tau=75e-6):  # 75µs US, 50µs Europe
    x = np.exp(-1 / (fs * tau))
    return lfilter([1 - x], [1, -x], audio)



def main():
    sdr = RtlSdr()
    sdr.sample_rate =  fs # Hz
    sdr.center_freq = f_CenterFrequ # Hz
    sdr.freq_correction = 60  # PPM
    sdr.gain = 30
    duration = 5  # seconds
    samples_needed = int(duration * sdr.sample_rate)
    print(f"We need {samples_needed} samples")
    number_of_samples = 256*1024
    audio_chunks = []
    audio_fs = 48000
    samples_collected = 0
    
    while samples_collected < samples_needed:
        samples = sdr.read_samples(number_of_samples)
        samples_collected += len(samples)
        print(f"We got {samples_collected} from {samples_needed}")
        decimate_factor = 10
        
        f_shift = f_SIGNAL - f_CenterFrequ
        baseband = mix_to_baseband(samples, f_shift, sdr.sample_rate)
        
        baseband, taps = lowpass_filter(
            baseband,
            cutoff_hz=75e3,
            _fs=sdr.sample_rate,
            num_taps=129
        )
        
        new_sample_rate = sdr.sample_rate / decimate_factor
        baseband = resample_poly(baseband, 1, decimate_factor)
        audio = fm_demod(baseband)
        audio = lowpass_audio(audio, new_sample_rate, cutoff=15000)
        audio = resample_poly(audio, up=audio_fs, down=int(new_sample_rate))
        audio = de_emphasis(audio, audio_fs)
        audio /= (np.max(np.abs(audio)) + 1e-9)
        audio_chunks.append(audio)
        # write wav
    
    sdr.close()
    # combine all chunks
    audio = np.concatenate(audio_chunks)
    write("radio.wav", audio_fs, np.int16(audio * 32767))
    
if __name__ == "__main__":
    main()
    
