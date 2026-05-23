from pydub import AudioSegment
import os

def batch_convert_m4a_to_wav(input_dir: str, output_dir: str = None):
    output_dir = output_dir or input_dir
    os.makedirs(output_dir, exist_ok=True)

    for filename in os.listdir(input_dir):
        if filename.lower().endswith(".m4a"):
            src = os.path.join(input_dir, filename)
            dst = os.path.join(output_dir, filename[:-4] + ".wav")
            AudioSegment.from_file(src, format="m4a").export(dst, format="wav")
            print(f"✓ {filename} → {filename[:-4]}.wav")

# Point this to your folder
batch_convert_m4a_to_wav(r"D:\ECE228\Project\audio\Shlok")