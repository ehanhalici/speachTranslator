{ pkgs ? import <nixpkgs> { config.allowUnfree = true; } }:

(pkgs.buildFHSEnv {
  name = "moshi-cuda-env";

  # Bu ortamın içinde bulunacak paketler
  targetPkgs = pkgs: (with pkgs; [
    # --- TEMEL ARAÇLAR ---
    python312
    uv
    git
    
    # --- DERLEME ARAÇLARI (Python.h hatasını çözenler) ---
    gcc         # C Derleyicisi
    gnumake     # Make aracı
    binutils    # Linker araçları
    
    # --- SES KÜTÜPHANELERİ ---
    portaudio
    libsndfile
    pkg-config
    alsa-lib

    # --- CUDA ve GPU ---
    cudaPackages.cudatoolkit
    cudaPackages.cudnn  # PyTorch performansı için ekledim
    linuxPackages.nvidia_x11
    
    # --- SİSTEM KÜTÜPHANELERİ ---
    zlib
    glib
    stdenv.cc.cc.lib
    numactl # Bazen GPU bellek yönetimi için istenir
  ]);

  # FHS ortamı içinde çoklu mimari desteği (Genellikle gerekli)
  multiPkgs = pkgs: (with pkgs; [ zlib ]);

  # Ortam açıldığında çalışacak komutlar
  runScript = "bash";

  # Ortam değişkenleri ve Başlangıç Ayarları
  profile = ''
    # 1. PYTHON HEADER DÜZELTMESİ (KRİTİK)
    # Python.h dosyasının derleyici tarafından bulunmasını sağlar.
    # FHS ortamında genellikle /usr/include altına linklenir ama garanti olsun diye kaynak path'i ekliyoruz.
    export CPATH=/usr/include/python3.12:${pkgs.python312}/include/python3.12:$CPATH
    export C_INCLUDE_PATH=$CPATH
    export CPLUS_INCLUDE_PATH=$CPATH

    # 2. CUDA ve GPU AYARLARI
    export CUDA_HOME=${pkgs.cudaPackages.cudatoolkit}
    export CUDA_PATH=${pkgs.cudaPackages.cudatoolkit}
    
    # Linker'ın kütüphaneleri bulması için
    export LIBRARY_PATH=/usr/lib:/usr/lib64:${pkgs.cudaPackages.cudatoolkit}/lib:${pkgs.linuxPackages.nvidia_x11}/lib:$LIBRARY_PATH
    export LD_LIBRARY_PATH=/run/opengl-driver/lib:/usr/lib:/usr/lib64:$LD_LIBRARY_PATH
    
    # 3. DERLEYİCİ TANIMLARI
    # PyTorch'un hangi gcc'yi kullanacağını netleştiriyoruz
    export CC=gcc
    export CXX=g++

    echo "--- Moshi FHS Ortamı (Python.h ve GCC Fixli) ---"
    
    # Otomatik venv aktivasyonu
    if [ -d ".venv" ]; then
      source .venv/bin/activate
      echo "✅ Sanal ortam (.venv) aktif edildi."
    else
      echo "⚠️ .venv klasörü bulunamadı. 'uv venv' ile oluşturabilirsiniz."
    fi
    
    echo "✅ Derleme araçları ve CUDA hazır."
  '';
}).env
