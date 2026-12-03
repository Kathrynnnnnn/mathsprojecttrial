
import tkinter as tk
from tkinter import messagebox
import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import queue

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ==========================================
# SONORA - LIVE FOURIER ANALYSER
# ==========================================

SAMPLE_RATE = 22050
BLOCK_SIZE = 2048
TOP_COMPONENTS = 12

audio_queue = queue.Queue(maxsize=1)

stream = None
running = False

# ==========================================
# WINDOW
# ==========================================

root = tk.Tk()
root.title("SONORA | Live Mathematics of Sound")
root.geometry("1100x850")
root.configure(bg="#171722")

# ==========================================
# GRAPH SETUP
# ==========================================

plt.rcParams["font.family"] = "DejaVu Sans"

fig, axes = plt.subplots(3, 1, figsize=(10, 7))

fig.patch.set_facecolor("#171722")

for ax in axes:
    ax.set_facecolor("#222231")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")

    for spine in ax.spines.values():
        spine.set_color("#777788")

    ax.grid(alpha=0.2)

# Original microphone waveform
line_original, = axes[0].plot(
    [], [], color="green", linewidth=1
)

axes[0].set_title(
    "LIVE MICROPHONE SIGNAL",
    color="white"
)

axes[0].set_ylabel("Amplitude")

# Sine components
line_sine, = axes[1].plot(
    [], [], color="red", linewidth=1
)

axes[1].set_title(
    "SINE COMPONENTS",
    color="white"
)

axes[1].set_ylabel("Amplitude")

# Cosine components
line_cosine, = axes[2].plot(
    [], [], color="blue", linewidth=1
)

axes[2].set_title(
    "COSINE COMPONENTS",
    color="white"
)

axes[2].set_ylabel("Amplitude")
axes[2].set_xlabel("Time (seconds)")

fig.tight_layout(pad=2)

canvas = FigureCanvasTkAgg(fig, master=root)

canvas.get_tk_widget().pack(
    fill="both",
    expand=True,
    padx=15,
    pady=10
)

# ==========================================
# MICROPHONE CALLBACK
# ==========================================

def microphone_callback(indata, frames, time_info, status):

    if status:
        pass

    audio_data = indata[:, 0].copy()

    # Keep only the latest audio frame
    try:
        audio_queue.put_nowait(audio_data)

    except queue.Full:

        try:
            audio_queue.get_nowait()
        except queue.Empty:
            pass

        try:
            audio_queue.put_nowait(audio_data)
        except queue.Full:
            pass


# ==========================================
# FOURIER DECOMPOSITION
# ==========================================

def analyse_signal(signal):

    N = len(signal)

    # Remove DC offset
    signal = signal - np.mean(signal)

    # Time axis
    t = np.arange(N) / SAMPLE_RATE

    # Apply window to reduce spectral leakage
    window = np.hanning(N)

    windowed_signal = signal * window

    # Fast Fourier Transform
    spectrum = np.fft.rfft(windowed_signal)

    frequencies = np.fft.rfftfreq(
        N,
        d=1 / SAMPLE_RATE
    )

    magnitudes = np.abs(spectrum)

    # Ignore DC and Nyquist bins
    valid_indices = np.arange(1, len(spectrum) - 1)

    # Find strongest frequency components
    strongest = valid_indices[
        np.argsort(magnitudes[valid_indices])[-TOP_COMPONENTS:]
    ]

    # Sort by frequency
    strongest = strongest[
        np.argsort(strongest)
    ]

    sine_wave = np.zeros(N)
    cosine_wave = np.zeros(N)

    n = np.arange(N)

    # Separate Fourier contributions
    for k in strongest:

        angle = 2 * np.pi * k * n / N

        cosine_amplitude = (
            2 * spectrum[k].real / N
        )

        sine_amplitude = (
            -2 * spectrum[k].imag / N
        )

        cosine_wave += (
            cosine_amplitude * np.cos(angle)
        )

        sine_wave += (
            sine_amplitude * np.sin(angle)
        )

    return t, signal, sine_wave, cosine_wave, frequencies, magnitudes


# ==========================================
# UPDATE GRAPHS
# ==========================================

def update_graph():

    global running

    if not running:
        return

    try:

        audio = audio_queue.get_nowait()

        t, original, sine, cosine, frequencies, magnitudes = (
            analyse_signal(audio)
        )

        # Update original waveform
        line_original.set_data(t, original)

        # Update sine components
        line_sine.set_data(t, sine)

        # Update cosine components
        line_cosine.set_data(t, cosine)

        # Update axes
        for ax in axes:

            ax.set_xlim(0, t[-1])

            ax.relim()
            ax.autoscale_view(scalex=False, scaley=True)

        # Identify strongest frequencies
        strongest = np.argsort(
            magnitudes[1:-1]
        )[-5:] + 1

        frequency_values = frequencies[strongest]

        frequency_label.config(
            text="DOMINANT FREQUENCIES: "
            + " | ".join(
                f"{f:.1f} Hz" for f in frequency_values[::-1]
            )
        )

        canvas.draw_idle()

    except queue.Empty:
        pass

    root.after(40, update_graph)


# ==========================================
# START MICROPHONE
# ==========================================

def start_microphone():

    global stream, running

    if running:
        return

    try:

        # Clear old audio
        while not audio_queue.empty():
            audio_queue.get_nowait()

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            callback=microphone_callback
        )

        stream.start()

        running = True

        status_label.config(
            text="● MICROPHONE ACTIVE",
            fg="#54D68B"
        )

        start_button.config(state="disabled")
        stop_button.config(state="normal")

        update_graph()

    except Exception as error:

        messagebox.showerror(
            "Microphone Error",
            str(error)
        )


# ==========================================
# STOP MICROPHONE
# ==========================================

def stop_microphone():

    global stream, running

    running = False

    if stream is not None:

        stream.stop()
        stream.close()
        stream = None

    status_label.config(
        text="● MICROPHONE OFF",
        fg="#F4B5D0"
    )

    start_button.config(state="normal")
    stop_button.config(state="disabled")


# ==========================================
# INTERFACE
# ==========================================

heading = tk.Label(
    root,
    text="SONORA",
    font=("Arial", 30, "bold"),
    fg="#F4B5D0",
    bg="#171722"
)

heading.pack(pady=(12, 2))

subtitle = tk.Label(
    root,
    text="LIVE SOUND ANALYSIS | FOURIER DECOMPOSITION",
    font=("Arial", 11),
    fg="white",
    bg="#171722"
)

subtitle.pack(pady=4)

button_frame = tk.Frame(
    root,
    bg="#171722"
)

button_frame.pack(pady=10)

start_button = tk.Button(
    button_frame,
    text="START LISTENING",
    command=start_microphone,
    bg="#F4B5D0",
    fg="#171722",
    font=("Arial", 11, "bold"),
    padx=20,
    pady=10
)

start_button.pack(side="left", padx=10)

stop_button = tk.Button(
    button_frame,
    text="STOP",
    command=stop_microphone,
    bg="#A8C9F0",
    fg="#171722",
    font=("Arial", 11, "bold"),
    padx=25,
    pady=10,
    state="disabled"
)

stop_button.pack(side="left", padx=10)

status_label = tk.Label(
    root,
    text="● MICROPHONE OFF",
    fg="#F4B5D0",
    bg="#171722",
    font=("Arial", 11, "bold")
)

status_label.pack(pady=5)

frequency_label = tk.Label(
    root,
    text="Waiting for audio...",
    fg="white",
    bg="#171722",
    font=("Arial", 10)
)

frequency_label.pack(pady=5)


def close_application():

    stop_microphone()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", close_application)

root.mainloop()
