{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

(pkgs.buildFHSEnv {
  name = "moshi-cuda-env";

  # Bu ortamın içinde bulunacak paketler
  targetPkgs = pkgs: (with pkgs; [
    python312Full
    uv
    git
    
    # Ses Kütüphaneleri (Moshi için şart)
    portaudio
    libsndfile
    pkg-config
    alsa-lib

    # CUDA ve GPU Sürücüleri
    cudaPackages.cudatoolkit
    linuxPackages.nvidia_x11
    
    # Pip tekerleklerinin (wheels) ihtiyaç duyduğu temel kütüphaneler
    zlib
    stdenv.cc.cc.lib
    glib
  ]);

  # Ortam açıldığında çalışacak komutlar
  runScript = "bash";

  # Ortam değişkenleri
  profile = ''
    export CUDA_PATH=${pkgs.cudatoolkit}
    # Nvidia sürücülerini görünür kılıyoruz
    export LD_LIBRARY_PATH=/run/opengl-driver/lib:/usr/lib64:$LD_LIBRARY_PATH
    
    echo "--- FHS Ortamı (Standard Linux Simülasyonu) ---"
    source .venv/bin/activate
    echo "Python ve CUDA hazır."
  '';
}).env
