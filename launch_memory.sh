ncu --target-processes all \
    --metrics=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum \
    --section=MemoryWorkloadAnalysis \
    --set=full \
    sh launch_energy.sh