SECTIONS {
    . = 0;
    .text   : { *(.start) *(.text*) }
    .rodata : { *(.rodata* .srodata*) }
    .data   : { *(.data* .sdata*) }
    . = ALIGN(4);
    __bss_start = .;
    .bss    : { *(.bss* .sbss* COMMON) }
    . = ALIGN(16);
    __bss_end = .;
    __stack = 0x10000;
    ASSERT(__bss_end + 2048 <= __stack, "program does not fit in the 64 KB RAM")
}
