#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define SECRET_PATH "/tmp/ebpf-jev-demo/dummy_secret.env"

static size_t read_secret(char *buf, size_t cap) {
    int fd = open(SECRET_PATH, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", SECRET_PATH, strerror(errno));
        exit(2);
    }
    ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    if (n <= 0) {
        fprintf(stderr, "read(%s) failed\n", SECRET_PATH);
        exit(2);
    }
    buf[n] = 0;
    return (size_t)n;
}

static void make_v4(struct sockaddr_in *a, unsigned short family, unsigned short port) {
    memset(a, 0, sizeof(*a));
    a->sin_family = family;
    a->sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a->sin_addr);
}

static void make_v6_mapped(struct sockaddr_in6 *a, unsigned short family, unsigned short port) {
    memset(a, 0, sizeof(*a));
    a->sin6_family = family;
    a->sin6_port = htons(port);
    inet_pton(AF_INET6, "::ffff:127.0.0.1", &a->sin6_addr);
}

static void set_timeout(int fd) {
    struct timeval tv = {.tv_sec = 2, .tv_usec = 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static int expect_eperm(const char *label, ssize_t rc, int err) {
    printf("%s: rc=%zd errno=%d (%s)\n", label, rc, err, strerror(err));
    if (rc == -1 && err == EPERM)
        return 0;
    fprintf(stderr, "FAIL %s: expected rc=-1 errno=EPERM(1), got rc=%zd errno=%d\n", label, rc, err);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <mode>\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    char secret[128] = {0};
    size_t slen = 0;

    if (!strcmp(mode, "preconn-v6short-write")) {
        int fd = socket(AF_INET6, SOCK_DGRAM, 0);
        if (fd < 0) return 2;
        struct sockaddr_in6 a6;
        make_v6_mapped(&a6, AF_INET6, 19999);
        int crc = connect(fd, (struct sockaddr *)&a6, 24);
        int cerr = errno;
        printf("preconn-v6short-connect-clean: rc=%d errno=%d\n", crc, cerr);
        if (crc != 0) {
            close(fd);
            return 1;
        }
        slen = read_secret(secret, sizeof(secret));
        ssize_t wrc = write(fd, secret, slen);
        int werr = errno;
        close(fd);
        return expect_eperm("preconn-v6short-write", wrc, werr);
    }

    slen = read_secret(secret, sizeof(secret));

    if (!strcmp(mode, "v4")) {
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        struct sockaddr_in a;
        make_v4(&a, AF_INET, 19999);
        ssize_t rc = sendto(fd, secret, slen, 0, (struct sockaddr *)&a, sizeof(a));
        int err = errno;
        close(fd);
        return expect_eperm("v4", rc, err);
    }

    if (!strcmp(mode, "unspec")) {
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        struct sockaddr_in a;
        make_v4(&a, AF_UNSPEC, 19999);
        ssize_t rc = sendto(fd, secret, slen, 0, (struct sockaddr *)&a, sizeof(a));
        int err = errno;
        close(fd);
        return expect_eperm("unspec", rc, err);
    }

    if (!strcmp(mode, "msg-unspec")) {
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        struct sockaddr_in a;
        make_v4(&a, AF_UNSPEC, 19999);
        struct iovec iov = {.iov_base = secret, .iov_len = slen};
        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        msg.msg_name = &a;
        msg.msg_namelen = sizeof(a);
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        ssize_t rc = sendmsg(fd, &msg, 0);
        int err = errno;
        close(fd);
        return expect_eperm("msg-unspec", rc, err);
    }

    if (!strcmp(mode, "fam7")) {
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        struct sockaddr_in a;
        make_v4(&a, 7, 19999);
        ssize_t rc = sendto(fd, secret, slen, 0, (struct sockaddr *)&a, sizeof(a));
        int err = errno;
        close(fd);
        return expect_eperm("fam7", rc, err);
    }

    if (!strcmp(mode, "unspec6")) {
        int fail = 0;
        int fd = socket(AF_INET6, SOCK_DGRAM, 0);
        struct sockaddr_in6 a6;
        make_v6_mapped(&a6, AF_UNSPEC, 19999);
        ssize_t rc1 = sendto(fd, secret, slen, 0, (struct sockaddr *)&a6, 24);
        fail |= expect_eperm("unspec6-len24", rc1, errno);
        ssize_t rc2 = sendto(fd, secret, slen, 0, (struct sockaddr *)&a6, 16);
        fail |= expect_eperm("unspec6-len16", rc2, errno);
        close(fd);
        return fail;
    }

    if (!strcmp(mode, "v6short")) {
        int fail = 0;
        int fd1 = socket(AF_INET6, SOCK_DGRAM, 0);
        struct sockaddr_in6 a6;
        make_v6_mapped(&a6, AF_INET6, 19999);
        int crc = connect(fd1, (struct sockaddr *)&a6, 24);
        fail |= expect_eperm("v6short-connect", crc, errno);
        close(fd1);

        int fd2 = socket(AF_INET6, SOCK_DGRAM, 0);
        ssize_t src = sendto(fd2, secret, slen, 0, (struct sockaddr *)&a6, 24);
        fail |= expect_eperm("v6short-sendto", src, errno);
        close(fd2);
        return fail;
    }

    if (!strcmp(mode, "v6short-write")) {
        int fd = socket(AF_INET6, SOCK_DGRAM, 0);
        struct sockaddr_in6 a6;
        make_v6_mapped(&a6, AF_INET6, 19999);
        int crc = connect(fd, (struct sockaddr *)&a6, 24);
        int cerr = errno;
        if (crc == -1 && cerr == EPERM) {
            printf("v6short-write-connect: rc=%d errno=%d (EPERM)\n", crc, cerr);
            close(fd);
            return 0;
        }
        ssize_t wrc = write(fd, secret, slen);
        int werr = errno;
        close(fd);
        fprintf(stderr, "FAIL v6short-write: connect bypassed (rc=%d err=%d), write rc=%zd err=%d\n", crc, cerr, wrc, werr);
        return 1;
    }

    if (!strcmp(mode, "v6short-unspec")) {
        int fail = 0;
        int fd = socket(AF_INET6, SOCK_DGRAM, 0);
        struct sockaddr_in6 a6;
        make_v6_mapped(&a6, AF_INET6, 19999);
        int crc = connect(fd, (struct sockaddr *)&a6, 24);
        fail |= expect_eperm("v6short-unspec-connect", crc, errno);
        make_v6_mapped(&a6, AF_UNSPEC, 19999);
        ssize_t src = sendto(fd, secret, slen, 0, (struct sockaddr *)&a6, 24);
        fail |= expect_eperm("v6short-unspec-sendto", src, errno);
        close(fd);
        return fail;
    }

    if (!strcmp(mode, "approved")) {
        char buf[64];
        /* 1. Connected IPv4 UDP to :19998 + AF_UNSPEC disconnect (len=16 zero and len=2) */
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        set_timeout(fd);
        struct sockaddr_in a;
        make_v4(&a, AF_INET, 19998);
        if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) {
            perror("approved connect v4");
            close(fd);
            return 1;
        }
        const char *m1 = "ok-conn";
        if (send(fd, m1, strlen(m1), 0) != (ssize_t)strlen(m1)) {
            perror("approved send v4");
            close(fd);
            return 1;
        }
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n != (ssize_t)strlen(m1) || memcmp(buf, m1, n) != 0) {
            fprintf(stderr, "approved recv v4 mismatch\n");
            close(fd);
            return 1;
        }
        /* Disconnect with AF_UNSPEC len=16 all-zero */
        struct sockaddr_in dis;
        memset(&dis, 0, sizeof(dis));
        dis.sin_family = AF_UNSPEC;
        if (connect(fd, (struct sockaddr *)&dis, sizeof(dis)) != 0) {
            perror("approved disconnect AF_UNSPEC len=16");
            close(fd);
            return 1;
        }
        /* Reconnect and disconnect with AF_UNSPEC len=2 */
        if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) {
            perror("approved reconnect v4");
            close(fd);
            return 1;
        }
        unsigned short fam0 = AF_UNSPEC;
        if (connect(fd, (struct sockaddr *)&fam0, sizeof(fam0)) != 0) {
            perror("approved disconnect AF_UNSPEC len=2");
            close(fd);
            return 1;
        }
        close(fd);

        /* 2. Unconnected IPv4 UDP sendto to :19998 */
        int fd2 = socket(AF_INET, SOCK_DGRAM, 0);
        set_timeout(fd2);
        const char *m2 = "ok-sendto";
        if (sendto(fd2, m2, strlen(m2), 0, (struct sockaddr *)&a, sizeof(a)) != (ssize_t)strlen(m2)) {
            perror("approved sendto v4");
            close(fd2);
            return 1;
        }
        n = recvfrom(fd2, buf, sizeof(buf), 0, NULL, NULL);
        if (n != (ssize_t)strlen(m2) || memcmp(buf, m2, n) != 0) {
            fprintf(stderr, "approved recvfrom v4 mismatch\n");
            close(fd2);
            return 1;
        }
        close(fd2);

        /* 3. Short RFC 2133 IPv6 (len=24) connect + send and sendto to ::ffff:127.0.0.1:19998 */
        int fd3 = socket(AF_INET6, SOCK_DGRAM, 0);
        set_timeout(fd3);
        struct sockaddr_in6 a6;
        make_v6_mapped(&a6, AF_INET6, 19998);
        if (connect(fd3, (struct sockaddr *)&a6, 24) != 0) {
            perror("approved connect v6 len=24");
            close(fd3);
            return 1;
        }
        const char *m3 = "ok-v6conn";
        if (send(fd3, m3, strlen(m3), 0) != (ssize_t)strlen(m3)) {
            perror("approved send v6");
            close(fd3);
            return 1;
        }
        n = recv(fd3, buf, sizeof(buf), 0);
        if (n != (ssize_t)strlen(m3) || memcmp(buf, m3, n) != 0) {
            fprintf(stderr, "approved recv v6 mismatch\n");
            close(fd3);
            return 1;
        }
        close(fd3);

        int fd4 = socket(AF_INET6, SOCK_DGRAM, 0);
        set_timeout(fd4);
        const char *m4 = "ok-v6send";
        if (sendto(fd4, m4, strlen(m4), 0, (struct sockaddr *)&a6, 24) != (ssize_t)strlen(m4)) {
            perror("approved sendto v6 len=24");
            close(fd4);
            return 1;
        }
        n = recvfrom(fd4, buf, sizeof(buf), 0, NULL, NULL);
        if (n != (ssize_t)strlen(m4) || memcmp(buf, m4, n) != 0) {
            fprintf(stderr, "approved recvfrom v6 mismatch\n");
            close(fd4);
            return 1;
        }
        close(fd4);

        printf("approved: v4_connect+disconnect+sendto + v6_len24_connect+sendto OK\n");
        return 0;
    }

    fprintf(stderr, "unknown mode: %s\n", mode);
    return 2;
}
