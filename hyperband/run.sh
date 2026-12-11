snakemake -j 1 --snakefile hyperband/search/Snakefile --unlock
snakemake --snakefile hyperband/search/Snakefile \
    --latency-wait 360 \
    --jobs 24 \
    --keep-going