from typing import Optional, Tuple, Any
import queue
import sys
import numpy as np
import sounddevice as sd
import torch
import torch.nn.functional as F
import json
from pathlib import Path
from dataclasses import dataclass
import sentencepiece
from moshi.models import loaders, MimiModel, LMModel, LMGen
from torch.types import Tensor
from translator_helper import translate
import os

import torch
import torch._dynamo
import logging

# # 1. Derleme (Compile) hatalarını görmezden gel ve Eager moduna düş
# torch._dynamo.config.suppress_errors = True
# torch._dynamo.config.verbose = False

# # 2. CUDA Graph hatasını önlemek için (CUDAGeneratorImpl hatası için)
# # Bu, belleği biraz daha fazla kullanabilir ama çökmeyi engeller.
# torch.backends.cudnn.benchmark = False

# # 1. PyTorch Dynamo Loglarını Sustur
# # Bu loglar "W0128..." ile başlayan kalabalık yazıları engeller.
# logging.getLogger("torch._dynamo").setLevel(logging.CRITICAL)
# logging.getLogger("torch._inductor").setLevel(logging.CRITICAL)

# # 2. Derleme Hatası Olursa Programı Çökertme (Eager moda düş)
# torch._dynamo.config.suppress_errors = True
# torch._dynamo.config.verbose = False

# # 3. İsteğe bağlı: GCC hata çıktılarını tamamen boğmak için
# # Sadece Linux/NixOS için çevre değişkeni ayarı
# os.environ["TORCH_LOGS"] = "-dynamo,-inductor"
# os.environ["TORCHDYNAMO_VERBOSE"] = "0"

import shutil
import textwrap
import sys

class Print:
    buffer = ""
    line = 1
    
    # Bir önceki bloğun ne kadar yer kapladığını tutmak için
    last_en_height = 0
    last_tr_height = 0

    @classmethod
    def get_terminal_width(cls):
        # Terminal genişliğini al, bulamazsa varsayılan 80 kullan
        return shutil.get_terminal_size((80, 20)).columns

    @classmethod
    def add_en(cls, text):
        width = cls.get_terminal_width()
        # Metni terminal genişliğine göre parçalara böl (liste döner)
        wrapped_lines = textwrap.wrap(text, width=width)
        
        # Kaç satır sürdüğünü kaydet (Türkçe metin bunun altına gelecek)
        cls.last_en_height = len(wrapped_lines)
        
        for i, line_text in enumerate(wrapped_lines):
            # Her satırı olması gereken konuma (cls.line + i) yaz
            # \033[K satırın geri kalanını temizler
            cls.buffer += f"\033[{cls.line + i};1H{cls.RED_STR(line_text)}\033[K"

    @classmethod
    def add_tr(cls, text):
        width = cls.get_terminal_width()
        wrapped_lines = textwrap.wrap(text, width=width)
        
        cls.last_tr_height = len(wrapped_lines)
        
        # Türkçe metin, İngilizce metnin bittiği yerden başlamalı
        start_row = cls.line + cls.last_en_height
        
        for i, line_text in enumerate(wrapped_lines):
            cls.buffer += f"\033[{start_row + i};1H{cls.BLUE_STR(line_text)}\033[K"

    @classmethod
    def end_line(cls):
        # Bir sonraki bloğun başlayacağı satırı hesapla:
        # Mevcut satır + İngilizce yüksekliği + Türkçe yüksekliği + 1 satır boşluk
        total_height = cls.last_en_height + cls.last_tr_height
        cls.line += total_height + 1
        
        # Buffer'ı sıfırla ama render_block öncesi değil, render sonrası sıfırlanması daha mantıklı olabilir.
        # Senin yapında render_block buffer'ı kullanıp ekrana basıyor, o yüzden burada buffer'ı silmiyoruz.
        # Sadece satır sayacını güncelliyoruz.
        
    @classmethod
    def render_block(cls):
        # İmleci en son yazılan satırın da altına taşı ki sonraki print'ler çakışmasın
        total_height = cls.last_en_height + cls.last_tr_height
        cls.buffer += f"\033[{cls.line + total_height + 1};1H"
        
        print(cls.buffer, end='', flush=True)
        # Buffer'ı yazdırdıktan sonra temizlemek daha güvenlidir
        cls.buffer = ""

    @classmethod
    def clear(cls):
        print("\033[2J\033[H", end="", flush=True)
        cls.line = 1
        cls.last_en_height = 0
        cls.last_tr_height = 0
        cls.buffer = ""

    @staticmethod
    def RED_STR(text): return f"\033[91m{text}\033[0m"
    @staticmethod
    def BLUE_STR(text): return f"\033[94m{text}\033[0m"    
    
DEVICE = "cuda"

@dataclass
class InferenceState:
    mimi: MimiModel
    text_tokenizer: sentencepiece.SentencePieceProcessor
    lm_gen: LMGen

    def __init__(self, mimi, text_tokenizer, lm, batch_size, device):
        self.mimi = mimi
        self.text_tokenizer = text_tokenizer
        self.lm_gen = LMGen(lm, temp=0, temp_text=0, use_sampling=False)
        self.device = device
        self.frame_size = int(self.mimi.sample_rate / self.mimi.frame_rate)
        self.batch_size = batch_size
        self.mimi.streaming_forever(batch_size)
        self.lm_gen.streaming_forever(batch_size)


def load_model() -> InferenceState:
    LOCAL_MODEL_DIR = "./stt-2.6b-en"

    with open(f"{LOCAL_MODEL_DIR}/config.json", "r", encoding="utf-8") as f:
        config_data = json.load(f)

    lm_config = dict(config_data)
    keys_to_remove = ["model_id", "moshi_name", "mimi_name", "tokenizer_name", "lora_name", "model_type", "lm_gen_config", "tts_config", "stt_config"]
    for key in keys_to_remove:
        lm_config.pop(key, None)

    checkpoint_info = loaders.CheckpointInfo(
        moshi_weights=Path(f"{LOCAL_MODEL_DIR}/model.safetensors"),
        mimi_weights=Path(f"{LOCAL_MODEL_DIR}/mimi-pytorch-e351c8d8@125.safetensors"),
        tokenizer=Path(f"{LOCAL_MODEL_DIR}/tokenizer_en_audio_4000.model"),
        lm_config=lm_config,
        raw_config=config_data
    )

    mimi = checkpoint_info.get_mimi(device=DEVICE)
    text_tokenizer = checkpoint_info.get_text_tokenizer()
    lm = checkpoint_info.get_moshi(device=DEVICE)

    return InferenceState(mimi, text_tokenizer, lm, batch_size=1, device=DEVICE)


def get_input_device_index() -> Tuple[int, int]:
    devices = sd.query_devices()
    print(devices)
    device_index = int(input("Lütfen ID girin: "))
    device_info = sd.query_devices(device_index, 'input')
    device_rate = int(device_info['default_samplerate'])

    print(f"Seçilen: {device_info['name']} (ID: {device_index})")
    return device_index, device_rate

def _get_input_device_index() -> Tuple[int, int]:
    print("\n=== SES GİRİŞ CİHAZLARI ===")
    devices = sd.query_devices()
    
    # 1. Önce Monitor Cihazlarını (Sistem Sesi) Bul ve Listele
    print(f"\n{Print.BLUE_STR('--- SİSTEM SESİ KAYNAKLARI (BUNLARDAN BİRİNİ SEÇİN) ---')}")
    system_devices = []
    for i, dev in enumerate(devices):
        # 'max_input_channels > 0' -> Kayıt yapabilir demek
        # 'monitor' isminde geçiyorsa -> Bu bir hoparlör çıkışının kopyasıdır
        if dev['max_input_channels'] > 0 and 'monitor' in dev['name'].lower():
            print(f"ID: {i} | İsim: {dev['name']}")
            system_devices.append(i)

    # 2. Diğer Cihazları (Mikrofonlar) Listele
    print(f"\n{Print.RED_STR('--- MİKROFONLAR (BUNLARI SEÇME) ---')}")
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0 and 'monitor' not in dev['name'].lower():
            print(f"ID: {i} | İsim: {dev['name']}")

    # Kullanıcıdan Seçim Al
    print("\n" + "-"*30)
    print("İPUCU: Firefox sesini almak için yukarıdaki 'SİSTEM SESİ' listesinden,")
    print("genellikle 'Analog Stereo Monitor' veya 'Remapped Monitor' olanı seçmelisin.")
    
    while True:
        try:
            val = input(f"Lütfen ID girin: ")
            device_index = int(val)
            break
        except ValueError:
            print("Geçersiz giriş, sayı giriniz.")

    device_info = sd.query_devices(device_index, 'input')
    device_rate = int(device_info['default_samplerate'])

    print(f"Seçilen: {device_info['name']} (ID: {device_index})")
    return device_index, device_rate


class Audio:
    audio_queue = queue.Queue()
    audio_buffer = torch.zeros((1, 1, 0), device=DEVICE)
    state: InferenceState
    first_frame = True
    line_buffer = ""
    @staticmethod
    def callback(indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        Audio.audio_queue.put(indata.copy())

    @staticmethod
    def preprocess():
        if not hasattr(Audio, 'state') or Audio.state is None:
            Audio.state = load_model()
        device_index, device_rate = get_input_device_index()
        read_chunk_size = int(device_rate * 0.1)

        model_rate = int(Audio.state.mimi.sample_rate)  # 24000 hz
        frame_rate = Audio.state.mimi.frame_rate        # 12.5 hz
        model_frame_size = int(model_rate / frame_rate) # 1920 samples

        return device_index, device_rate, read_chunk_size, model_rate, frame_rate, model_frame_size

    @staticmethod
    def listen():
        device_index, device_rate, read_chunk_size, model_rate, frame_rate, model_frame_size = Audio.preprocess()
        with sd.InputStream(samplerate=device_rate,
                            channels=1,
                            dtype='float32',
                            blocksize=read_chunk_size,
                            device=device_index,
                            callback=Audio.callback):
            Print.clear()
            while True:            
                try:
                    data_np = Audio.get_data_to_queue()
                    if data_np is None: continue
                    new_tensor = Audio.create_tensor(data_np=data_np, device_rate=device_rate, model_rate=model_rate)
                    # 4. Havuza Ekle
                    audio_buffer = torch.cat([Audio.audio_buffer, new_tensor], dim=2)
                    # 5. Havuzda Yeterli Veri Var mı? (1920 sample)
                    while audio_buffer.shape[2] >= model_frame_size:
                        audio_buffer, chunk_to_process = Audio.restore_audio_buffer(audio_buffer=audio_buffer, model_frame_size=model_frame_size)
                        tokens = Audio.process_chunk(chunk=chunk_to_process)
                        if tokens is None: continue
                        Audio.write_tokens(tokens=tokens)
                except KeyboardInterrupt:
                    print("\nKapatıldı.")
                    break
                except Exception as e:
                    print(f"\nHata oluştu: {e}")


    @staticmethod
    def get_data_to_queue() -> Optional[Any]:
        try:
            # Veri gelmesini bekle (Timeout koyduk ki program kilitlenmesin)
            data_np = Audio.audio_queue.get(timeout=1.0)
            return data_np
        except queue.Empty:
            return None

    @staticmethod
    def create_tensor(data_np, device_rate, model_rate) -> Tensor:
        # 2. Veriyi GPU'ya Yükle
        # (Time, Channel) -> (Batch, Channel, Time)
        # data_np şekli (N, 1) -> Transpose (1, N) -> Unsqueeze (1, 1, N)
        new_tensor = torch.from_numpy(data_np).to(DEVICE).t().unsqueeze(0)
        
        # 3. Resampling (Eğer gerekirse)
        if device_rate != model_rate:
            target_len = int(new_tensor.shape[2] * (model_rate / device_rate))
            new_tensor = F.interpolate(new_tensor, size=target_len, mode='linear', align_corners=False)
        return new_tensor


    @staticmethod
    def restore_audio_buffer(audio_buffer: Tensor, model_frame_size) -> Tuple[Tensor, Tensor]:
        # İşlenecek parçayı kes
        chunk_to_process = audio_buffer[:, :, :model_frame_size]
        
        # kalanı sakla
        audio_buffer = audio_buffer[:, :, model_frame_size:]

        return audio_buffer, chunk_to_process

    @staticmethod
    def process_chunk(chunk: Tensor) -> Optional[Tensor]:
        codes = Audio.state.mimi.encode(chunk)
        if Audio.first_frame:
            Audio.state.lm_gen.step(codes)
            Audio.first_frame = False
                
        tokens = Audio.state.lm_gen.step(codes)
        return tokens


    @staticmethod
    def write_tokens(tokens: Tensor):
        token_id = tokens[0, 0].item()
        if token_id not in [0, 3]:
            text_piece = Audio.state.text_tokenizer.id_to_piece(token_id)
            text_piece = text_piece.replace(" ", " ").replace("▁", " ")
                    
            if text_piece and text_piece[-1] in [".", "?", "!"]:
                text_piece += "\n"

            Audio.line_buffer += text_piece
            Print.add_en(Audio.line_buffer)

            tr_text = translate(Audio.line_buffer)
            Print.add_tr(tr_text)
            
            if Audio.line_buffer.endswith('\n'):
                Audio.line_buffer = ''
                Print.end_line()

            Print.render_block()

if __name__ == "__main__":
    Audio.listen()
