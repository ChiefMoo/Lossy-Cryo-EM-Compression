# Exploration Tool

### How to Install

Try `pip install requirements.txt` to initialize environment. (make sure corresponding version of CUDA Toolkit and PyTorch have been installed.)

### Compression

execute command `python train.py -v <source_volume> -o <output_dir> -r <compression_ratio> --cuda` for compressing Cryo-EM data.

### Decompression

execute command `python decompresser.py -f <compressed_file> -c <config_file>` for decompressing data.

### Use Precomputed for Exploration

Make sure you have unzipped `data.rar` at **root directory**.

* Entrance: `main.py`
* *load file* dialog need a protein **folder** input (e.g. folder 0417)