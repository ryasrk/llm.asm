echo "$$" > /sys/fs/cgroup/jev/cgroup.procs || exit 1
PS1='\[\e[1;36m\]jev\[\e[0m\] /work $ '
printf '\033[?7h\033[2J\033[H\033[1;36meBPF-Jev   /   monitored guest shell\033[0m\n\n'
printf '%s\n' 'demo/1_dev_normal.py' 'demo/2_dev_env_local.py' 'demo/3_exfil_fork_chain.py' 'demo/4_hotswap_weights.sh'
printf '\nCtrl-b z  zoom pane     Ctrl-b d  detach\n\n'
: > "$JEV_DEMO_RUN/ready"
