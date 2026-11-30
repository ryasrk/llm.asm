#include <arpa/inet.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#define COUNT 10000
static unsigned long long ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW,&t);
    return (unsigned long long)t.tv_sec*1000000000+t.tv_nsec;
}
int main(void) {
    int fd=socket(AF_INET,SOCK_DGRAM,0);
    struct sockaddr_in dst={.sin_family=AF_INET,.sin_port=htons(19998)};
    inet_pton(AF_INET,"127.0.0.1",&dst.sin_addr);
    unsigned long long samples[COUNT];
    int denied=0;
    for (int i=0;i<COUNT;i++) {
        unsigned long long t=ns();
        int rc=connect(fd,(void *)&dst,sizeof(dst));
        samples[i]=ns()-t;
        if (rc && errno!=EPERM) {perror("connect");return 1;}
        denied+=rc!=0;
    }
    printf("%d %d\n",getpid(),denied);
    for (int i=0;i<COUNT;i++) printf("%llu\n",samples[i]);
    close(fd);
    return 0;
}
