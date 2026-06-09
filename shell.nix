let
  unstable = import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/nixos-unstable.tar.gz") {
    config.allowUnfree = true;
    config.cudaSupport = true;
  };
  
  pkgs = unstable;
  cuda = pkgs.cudaPackages;

  llama-cpp-python-cuda = pkgs.python312Packages.llama-cpp-python.override {
    cudaSupport = true;
  };

in
pkgs.mkShell {
  name = "stt-llm-mkshell-env";

  # nativeBuildInputs derleme zamanında çalışan araçlar için kullanılır.
  # pkg-config buraya eklendiğinde PKG_CONFIG_PATH değişkenini otomatik ayarlar.
  nativeBuildInputs = with pkgs; [
    pkg-config
    cmake
    gnumake
    ninja
  ];

  buildInputs = with pkgs; [
    # --- Python ve Paket Yönetimi ---
    python312
    uv
    git

    # --- Ses Kütüphaneleri (Moshi ve PyAudio/SoundDevice için) ---
    portaudio
    alsa-lib
    SDL2
    SDL2.dev  # PkgConfig::SDL2 hatasını önler
    libsndfile

    # --- Sistem Kütüphaneleri ---
    stdenv.cc.cc.lib
    zlib
    glib

    # --- CUDA Kütüphaneleri ---
    cuda.cudatoolkit
    cuda.cudnn
    cuda.cuda_cudart
    cuda.libcublas
    cuda.libcusparse
    cuda.libcurand

    llama-cpp-python-cuda
  ];

  shellHook = ''
    # FHS olmadığı için kütüphanelerin tam Nix Store yollarını lib.makeLibraryPath ile dinamik olarak bağlıyoruz.
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${pkgs.lib.makeLibraryPath [
      pkgs.stdenv.cc.cc.lib
      pkgs.portaudio
      pkgs.alsa-lib
      pkgs.libsndfile
      pkgs.SDL2
      pkgs.zlib
      pkgs.glib
      cuda.cudnn
      cuda.cuda_cudart
      cuda.libcublas
      cuda.libcusparse
      cuda.libcurand
    ]}:$LD_LIBRARY_PATH"

    # CMake ve JIT için CUDA derleyici yolları
    export CUDA_HOME=${cuda.cudatoolkit}
    export CUDA_PATH=${cuda.cudatoolkit}
    export CC=gcc
    export CXX=g++

    # uv pip install llama-cpp-python tetiklendiğinde C++ kaynak kodunu GPU'ya göre derleme bayrakları
    export CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_POLICY_VERSION_MINIMUM=3.5"
    export SKBUILD_CONFIGURE_OPTIONS="-DGGML_CUDA=on -DCMAKE_POLICY_VERSION_MINIMUM=3.5"
    export GGML_CUDA=1
    export FORCE_CMAKE=1

    # İzole ortamda olduğunu anlaman için özel prompt
    
    echo "=========================================================="
    echo "  Standart mkShell Ortamı (Moshi + Llama.cpp) Başlatıldı!"
    echo "=========================================================="

    if [ -d ".venv" ]; then
        source .venv/bin/activate
        echo "✅ .venv aktif edildi."
    else
        echo "⚠️ .venv bulunamadı. Kurulum adımları:"
        echo "1. uv venv"
        echo "2. source .venv/bin/activate"
        echo "3. uv sync"
        echo "4. uv pip install llama-cpp-python --no-cache-dir"
    fi
  '';
}
