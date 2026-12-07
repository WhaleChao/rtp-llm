#define _DEFAULT_SOURCE

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char dev_name[64];
    uint8_t gid[16];
    uint16_t lid;
    uint8_t port_num;
    uint8_t active_mtu;
    uint8_t link_layer;
    uint8_t gid_index;
    uint8_t max_rd_atomic;
    uint8_t _pad;
} ckpt_rdma_info_t;

uint64_t ckpt_rdma_mmap_ro(int fd, size_t len) {
    if (fd < 0 || len == 0) {
        return 0;
    }
    void *p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
    return (p == MAP_FAILED) ? 0 : (uint64_t)(uintptr_t)p;
}

uint64_t ckpt_rdma_mmap_priv_rw(int fd, size_t len) {
    if (fd < 0 || len == 0) {
        return 0;
    }
    void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    return (p == MAP_FAILED) ? 0 : (uint64_t)(uintptr_t)p;
}

void ckpt_rdma_munmap(uint64_t addr, size_t len) {
    if (addr != 0 && len > 0) {
        (void)munmap((void *)(uintptr_t)addr, len);
    }
}

#if defined(CKPT_CACHE_USE_IBVERBS) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#define CKPT_RDMA_ENABLED 1
#endif
#endif

#ifndef CKPT_RDMA_ENABLED
#define CKPT_RDMA_ENABLED 0
#endif

#if CKPT_RDMA_ENABLED
#include <infiniband/verbs.h>

typedef struct {
    struct ibv_context *ib;
    struct ibv_pd *pd;
    ckpt_rdma_info_t info;
} ckpt_rdma_ctx_t;

typedef struct {
    ckpt_rdma_ctx_t *ctx;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    uint32_t psn;
} ckpt_rdma_qp_t;

static int is_ipv4_mapped_gid(const union ibv_gid *gid) {
    return gid->global.subnet_prefix == 0 && gid->raw[10] == 0xff &&
           gid->raw[11] == 0xff && gid->raw[12] != 127;
}

static int is_valid_gid_entry(const struct ibv_gid_entry *e, int port) {
    if ((int)e->port_num != port || e->gid.global.interface_id == 0) {
        return 0;
    }
    if (e->gid_type == IBV_GID_TYPE_ROCE_V2 &&
        (e->gid.global.subnet_prefix & 0xffffULL) == 0x80feULL) {
        return 0; /* ignore IPv6 link-local fe80:: */
    }
    return 1;
}

static int gid_entry_rank(const struct ibv_gid_entry *e) {
    int v4 = is_ipv4_mapped_gid(&e->gid);
    if (e->gid_type == IBV_GID_TYPE_ROCE_V2) {
        return v4 ? 4 : 3;
    }
    if (e->gid_type == IBV_GID_TYPE_IB) {
        return v4 ? 2 : 1;
    }
    return 0;
}

static int pick_gid(struct ibv_context *ib, uint8_t port, uint8_t *out_idx,
                    union ibv_gid *out_gid) {
    struct ibv_gid_entry entries[32];
    ssize_t n = ibv_query_gid_table(ib, entries, 32, 0);
    int best_rank = -1;
    int best_idx = -1;
    for (ssize_t i = 0; i < n; i++) {
        if (!is_valid_gid_entry(&entries[i], port)) {
            continue;
        }
        int r = gid_entry_rank(&entries[i]);
        if (r > best_rank) {
            best_rank = r;
            best_idx = (int)entries[i].gid_index;
            *out_gid = entries[i].gid;
        }
    }
    if (best_idx >= 0) {
        *out_idx = (uint8_t)best_idx;
        return 0;
    }
    static const uint8_t fallbacks[2] = {3, 0};
    for (size_t k = 0; k < 2; k++) {
        union ibv_gid g;
        if (ibv_query_gid(ib, port, fallbacks[k], &g) == 0 &&
            (g.global.subnet_prefix != 0 || g.global.interface_id != 0)) {
            *out_idx = fallbacks[k];
            *out_gid = g;
            return 0;
        }
    }
    return -1;
}

void *ckpt_rdma_open(const char *dev_name, ckpt_rdma_info_t *out_info) {
    if (!out_info) {
        return NULL;
    }
    int nr = 0;
    struct ibv_device **devs = ibv_get_device_list(&nr);
    if (!devs || nr <= 0) {
        if (devs) {
            ibv_free_device_list(devs);
        }
        return NULL;
    }
    int explicit_name = (dev_name != NULL && dev_name[0] != '\0');
    int passes = explicit_name ? 1 : 2;
    ckpt_rdma_ctx_t *res = NULL;

    for (int pass = 0; pass < passes && !res; pass++) {
        for (int i = 0; i < nr && !res; i++) {
            const char *name = ibv_get_device_name(devs[i]);
            if (!name) {
                continue;
            }
            if (explicit_name && strcmp(name, dev_name) != 0) {
                continue;
            }
            if (!explicit_name && pass == 0 && strncmp(name, "mlx5_bond", 9) != 0) {
                continue;
            }
            struct ibv_context *ib = ibv_open_device(devs[i]);
            if (!ib) {
                continue;
            }
            struct ibv_device_attr dev_attr;
            if (ibv_query_device(ib, &dev_attr) != 0) {
                ibv_close_device(ib);
                continue;
            }
            for (uint8_t p = 1; p <= dev_attr.phys_port_cnt; p++) {
                struct ibv_port_attr pattr;
                union ibv_gid gid;
                uint8_t gid_idx = 0;
                if (ibv_query_port(ib, p, &pattr) != 0 ||
                    pattr.state != IBV_PORT_ACTIVE) {
                    continue;
                }
                if (pick_gid(ib, p, &gid_idx, &gid) != 0) {
                    continue;
                }
                struct ibv_pd *pd = ibv_alloc_pd(ib);
                if (!pd) {
                    continue;
                }
                res = (ckpt_rdma_ctx_t *)calloc(1, sizeof(*res));
                if (!res) {
                    ibv_dealloc_pd(pd);
                    continue;
                }
                res->ib = ib;
                res->pd = pd;
                snprintf(res->info.dev_name, sizeof(res->info.dev_name), "%s", name);
                memcpy(res->info.gid, gid.raw, 16);
                res->info.lid = pattr.lid;
                res->info.port_num = p;
                res->info.active_mtu = (uint8_t)pattr.active_mtu;
                res->info.link_layer = pattr.link_layer;
                res->info.gid_index = gid_idx;
                int mra = dev_attr.max_qp_rd_atom < dev_attr.max_qp_init_rd_atom
                              ? dev_attr.max_qp_rd_atom
                              : dev_attr.max_qp_init_rd_atom;
                if (mra > 16) {
                    mra = 16;
                }
                if (mra < 1) {
                    mra = 1;
                }
                res->info.max_rd_atomic = (uint8_t)mra;
                *out_info = res->info;
                break;
            }
            if (!res) {
                ibv_close_device(ib);
            }
        }
    }
    ibv_free_device_list(devs);
    return res;
}

void ckpt_rdma_close(void *ctx_ptr) {
    ckpt_rdma_ctx_t *ctx = (ckpt_rdma_ctx_t *)ctx_ptr;
    if (!ctx) {
        return;
    }
    if (ctx->pd) {
        ibv_dealloc_pd(ctx->pd);
    }
    if (ctx->ib) {
        ibv_close_device(ctx->ib);
    }
    free(ctx);
}

void *ckpt_rdma_reg_mr(void *ctx_ptr, uint64_t addr, size_t len, int flags,
                       uint32_t *out_lkey, uint32_t *out_rkey, int *out_errno) {
    ckpt_rdma_ctx_t *ctx = (ckpt_rdma_ctx_t *)ctx_ptr;
    if (!ctx || addr == 0 || len == 0) {
        if (out_errno) {
            *out_errno = EINVAL;
        }
        return NULL;
    }
    int access = 0;
    if (flags & 1) {
        access |= IBV_ACCESS_LOCAL_WRITE;
    }
    if (flags & 2) {
        access |= IBV_ACCESS_REMOTE_READ;
    }
    errno = 0;
    struct ibv_mr *mr = ibv_reg_mr(ctx->pd, (void *)(uintptr_t)addr, len, access);
    if (!mr) {
        if (out_errno) {
            *out_errno = errno ? errno : EIO;
        }
        return NULL;
    }
    if (out_errno) {
        *out_errno = 0;
    }
    if (out_lkey) {
        *out_lkey = mr->lkey;
    }
    if (out_rkey) {
        *out_rkey = mr->rkey;
    }
    return mr;
}

void ckpt_rdma_dereg_mr(void *mr_ptr) {
    if (mr_ptr) {
        (void)ibv_dereg_mr((struct ibv_mr *)mr_ptr);
    }
}

void *ckpt_rdma_qp_create(void *ctx_ptr, uint32_t *out_qpn, uint32_t *out_psn) {
    ckpt_rdma_ctx_t *ctx = (ckpt_rdma_ctx_t *)ctx_ptr;
    if (!ctx || !out_qpn || !out_psn) {
        return NULL;
    }
    struct ibv_cq *cq = ibv_create_cq(ctx->ib, 64, NULL, NULL, 0);
    if (!cq) {
        return NULL;
    }
    struct ibv_qp_init_attr init_attr;
    memset(&init_attr, 0, sizeof(init_attr));
    init_attr.send_cq = cq;
    init_attr.recv_cq = cq;
    init_attr.qp_type = IBV_QPT_RC;
    init_attr.cap.max_send_wr = 32;
    init_attr.cap.max_recv_wr = 4;
    init_attr.cap.max_send_sge = 1;
    init_attr.cap.max_recv_sge = 1;
    struct ibv_qp *ib_qp = ibv_create_qp(ctx->pd, &init_attr);
    if (!ib_qp) {
        ibv_destroy_cq(cq);
        return NULL;
    }
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = ctx->info.port_num;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (ibv_modify_qp(ib_qp, &attr, mask) != 0) {
        ibv_destroy_qp(ib_qp);
        ibv_destroy_cq(cq);
        return NULL;
    }
    ckpt_rdma_qp_t *qp = (ckpt_rdma_qp_t *)calloc(1, sizeof(*qp));
    if (!qp) {
        ibv_destroy_qp(ib_qp);
        ibv_destroy_cq(cq);
        return NULL;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    qp->ctx = ctx;
    qp->cq = cq;
    qp->qp = ib_qp;
    qp->psn = ((uint32_t)ts.tv_nsec ^ (uint32_t)(uintptr_t)qp) & 0x00ffffffU;
    *out_qpn = ib_qp->qp_num;
    *out_psn = qp->psn;
    return qp;
}

int ckpt_rdma_qp_connect(void *qp_ptr, uint32_t r_qpn, uint32_t r_psn,
                         uint16_t r_lid, const uint8_t *r_gid, uint8_t r_mtu) {
    ckpt_rdma_qp_t *qp = (ckpt_rdma_qp_t *)qp_ptr;
    if (!qp || !r_gid) {
        return -EINVAL;
    }
    uint8_t local_mtu = qp->ctx->info.active_mtu;
    uint8_t mtu = (r_mtu > 0 && r_mtu < local_mtu) ? r_mtu : local_mtu;

    struct ibv_qp_attr rtr;
    memset(&rtr, 0, sizeof(rtr));
    rtr.qp_state = IBV_QPS_RTR;
    rtr.path_mtu = (enum ibv_mtu)mtu;
    rtr.dest_qp_num = r_qpn;
    rtr.rq_psn = r_psn & 0x00ffffffU;
    rtr.max_dest_rd_atomic = qp->ctx->info.max_rd_atomic;
    rtr.min_rnr_timer = 12;
    rtr.ah_attr.dlid = r_lid;
    rtr.ah_attr.port_num = qp->ctx->info.port_num;
    if (qp->ctx->info.link_layer == IBV_LINK_LAYER_ETHERNET || r_lid == 0) {
        rtr.ah_attr.is_global = 1;
        rtr.ah_attr.grh.sgid_index = qp->ctx->info.gid_index;
        rtr.ah_attr.grh.hop_limit = 64;
        memcpy(rtr.ah_attr.grh.dgid.raw, r_gid, 16);
    }
    int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                   IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                   IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
    if (ibv_modify_qp(qp->qp, &rtr, rtr_mask) != 0) {
        return -errno ? -errno : -EIO;
    }

    struct ibv_qp_attr rts;
    memset(&rts, 0, sizeof(rts));
    rts.qp_state = IBV_QPS_RTS;
    rts.timeout = 18;
    rts.retry_cnt = 7;
    rts.rnr_retry = 7;
    rts.sq_psn = qp->psn;
    rts.max_rd_atomic = qp->ctx->info.max_rd_atomic;
    int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                   IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
    if (ibv_modify_qp(qp->qp, &rts, rts_mask) != 0) {
        return -errno ? -errno : -EIO;
    }
    return 0;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int ckpt_rdma_read(void *qp_ptr, uint64_t laddr, uint32_t lkey,
                   uint64_t raddr, uint32_t rkey, uint32_t length,
                   int timeout_ms) {
    ckpt_rdma_qp_t *qp = (ckpt_rdma_qp_t *)qp_ptr;
    if (!qp) {
        return -EINVAL;
    }
    if (length == 0) {
        return 0;
    }
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = laddr;
    sge.length = length;
    sge.lkey = lkey;

    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = 1;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_READ;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = raddr;
    wr.wr.rdma.rkey = rkey;

    struct ibv_send_wr *bad_wr = NULL;
    if (ibv_post_send(qp->qp, &wr, &bad_wr) != 0) {
        return -EIO;
    }

    uint64_t deadline = monotonic_ns() + (uint64_t)(timeout_ms > 0 ? timeout_ms : 15000) * 1000000ULL;
    for (int iter = 0;; iter++) {
        struct ibv_wc wc;
        int n = ibv_poll_cq(qp->cq, 1, &wc);
        if (n > 0) {
            return (wc.status == IBV_WC_SUCCESS) ? 0 : (-1000 - (int)wc.status);
        }
        if (n < 0) {
            return -EIO;
        }
        if (monotonic_ns() >= deadline) {
            return -ETIMEDOUT;
        }
        if (iter >= 2000) {
            usleep(20);
        }
    }
}

void ckpt_rdma_qp_destroy(void *qp_ptr) {
    ckpt_rdma_qp_t *qp = (ckpt_rdma_qp_t *)qp_ptr;
    if (!qp) {
        return;
    }
    if (qp->qp) {
        (void)ibv_destroy_qp(qp->qp);
    }
    if (qp->cq) {
        (void)ibv_destroy_cq(qp->cq);
    }
    free(qp);
}

#else

void *ckpt_rdma_open(const char *dev_name, ckpt_rdma_info_t *out_info) {
    (void)dev_name;
    (void)out_info;
    return NULL;
}

void ckpt_rdma_close(void *ctx_ptr) { (void)ctx_ptr; }

void *ckpt_rdma_reg_mr(void *ctx_ptr, uint64_t addr, size_t len, int flags,
                       uint32_t *out_lkey, uint32_t *out_rkey, int *out_errno) {
    (void)ctx_ptr;
    (void)addr;
    (void)len;
    (void)flags;
    (void)out_lkey;
    (void)out_rkey;
    if (out_errno) {
        *out_errno = ENOSYS;
    }
    return NULL;
}

void ckpt_rdma_dereg_mr(void *mr_ptr) { (void)mr_ptr; }

void *ckpt_rdma_qp_create(void *ctx_ptr, uint32_t *out_qpn, uint32_t *out_psn) {
    (void)ctx_ptr;
    (void)out_qpn;
    (void)out_psn;
    return NULL;
}

int ckpt_rdma_qp_connect(void *qp_ptr, uint32_t r_qpn, uint32_t r_psn,
                         uint16_t r_lid, const uint8_t *r_gid, uint8_t r_mtu) {
    (void)qp_ptr;
    (void)r_qpn;
    (void)r_psn;
    (void)r_lid;
    (void)r_gid;
    (void)r_mtu;
    return -ENOSYS;
}

int ckpt_rdma_read(void *qp_ptr, uint64_t laddr, uint32_t lkey,
                   uint64_t raddr, uint32_t rkey, uint32_t length,
                   int timeout_ms) {
    (void)qp_ptr;
    (void)laddr;
    (void)lkey;
    (void)raddr;
    (void)rkey;
    (void)length;
    (void)timeout_ms;
    return -ENOSYS;
}

void ckpt_rdma_qp_destroy(void *qp_ptr) { (void)qp_ptr; }

#endif
