#!/bin/bash
# Size and static stack analysis of the deployable pipeline (mcu_wrap.c main loop) for Cortex-M0+ and Cortex-M4F.
cd "$(dirname "$0")"
C=../../c
for core in m0plus m4f; do
  if [ $core = m0plus ]; then F="-mcpu=cortex-m0plus -mthumb -mfloat-abi=soft"; else F="-mcpu=cortex-m4 -mthumb -mfloat-abi=hard -mfpu=fpv4-sp-d16"; fi
  rm -rf $core; mkdir -p $core; cd $core
  arm-none-eabi-gcc $F -O2 -fno-math-errno -ffunction-sections -fdata-sections -fstack-usage -fcallgraph-info=su -I$C -c $C/mcu_wrap.c $C/ecg_pipeline.c || exit 1
  arm-none-eabi-gcc $F -O2 --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -o fw.elf mcu_wrap.o ecg_pipeline.o -lm 2>/dev/null || exit 1
  echo "== $core"; arm-none-eabi-size fw.elf; arm-none-eabi-size -A fw.elf | grep -E "^\.(text|rodata|data|bss) "
  cd ..
done
