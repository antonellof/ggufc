/* PID 1 of the benchmark initramfs: the same model and question answered by Linux +
 * llama.cpp, for bench/image.py. Mounts /proc and /sys, prints one marker line, runs the
 * command in /args (one argument per line) with stdout on the console and stderr
 * dropped (llama.cpp's logs; the GGUFC image prints no logs either), then powers off.
 * Built static: zig cc -target aarch64-linux-musl -O2 -static -o init init.c */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/wait.h>
#include <unistd.h>

int main(void) {
    static char buf[4096];
    char *argv[64];
    int argc = 0, fd, n;
    pid_t pid;
    mount("proc", "/proc", "proc", 0, 0);
    mount("sysfs", "/sys", "sysfs", 0, 0);
    fd = open("/args", O_RDONLY);
    n = fd < 0 ? 0 : (int)read(fd, buf, sizeof buf - 1);
    buf[n > 0 ? n : 0] = 0;
    for (char *s = strtok(buf, "\n"); s && argc < 63; s = strtok(0, "\n")) argv[argc++] = s;
    argv[argc] = 0;
    write(1, "ggufc-init: exec\n", 17);
    if (argc && (pid = fork()) == 0) {
        int null = open("/dev/null", O_WRONLY);
        if (null >= 0) dup2(null, 2);
        execv(argv[0], argv);
        _exit(127);
    }
    if (argc) waitpid(pid, 0, 0);
    write(1, "\nggufc-init: done\n", 18);
    sync();
    reboot(RB_POWER_OFF);
    for (;;) pause();
}
