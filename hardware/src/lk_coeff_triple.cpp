#include <ap_fixed.h>
#include <ap_int.h>
#include <hls_math.h>
#include <hls_stream.h>

#define IMAGE_LEVEL0_WIDTH 64
#define IMAGE_LEVEL0_HEIGHT 64
#define IMAGE_LEVEL1_WIDTH 32
#define IMAGE_LEVEL1_HEIGHT 32
#define IMAGE_LEVEL2_WIDTH 16
#define IMAGE_LEVEL2_HEIGHT 16
#define MAX_IMAGE_SIZE (IMAGE_LEVEL0_WIDTH * IMAGE_LEVEL0_HEIGHT)
#define MAX_FEATURES_PER_FRAME 150
#define LK_PARALLEL_CORES 3
#define MAX_FEATURE_BATCHES ((MAX_FEATURES_PER_FRAME + LK_PARALLEL_CORES - 1) / LK_PARALLEL_CORES)
#define PATCH_WORDS_64 (MAX_IMAGE_SIZE / 8)
#define MAX_PATCH_WORDS_PER_LANE (MAX_FEATURE_BATCHES * PATCH_WORDS_64)
#define MAX_PACKED_PATCH_WORDS_PER_LANE (2 * MAX_PATCH_WORDS_PER_LANE)
#define LK_WINDOW_RADIUS 5
#define LK_WINDOW_SIZE (2 * LK_WINDOW_RADIUS + 1)
#define GRAD_KERNEL_RADIUS 2
#define MAX_ITERATIONS 7

typedef ap_uint<8> gray_pixel;
typedef ap_fixed<40, 8> flow_data;
typedef ap_fixed<25, 12> Igrad;
typedef ap_fixed<56, 30> coefficient_sum;

namespace gaussian_stream {

static void read_base(const ap_uint<64>* input, gray_pixel* level0,
                      hls::stream<ap_uint<64> >& pixels) {
#pragma HLS INLINE off
    for (int i=0; i<512; ++i) {
#pragma HLS PIPELINE II=1
        const ap_uint<64> word=input[i];
        for (int p=0; p<8; ++p) {
#pragma HLS UNROLL
            level0[8*i+p]=word.range(8*p+7,8*p);
        }
        pixels.write(word);
    }
}

template<int N, int V>
static void down(hls::stream<ap_uint<8*V> >& input,
                 hls::stream<ap_uint<4*V> >& output) {
#pragma HLS INLINE off
    const int WORDS=N/V;
    ap_uint<8*V> row0[WORDS],row1[WORDS],row2[WORDS],row3[WORDS];
#pragma HLS BIND_STORAGE variable=row0 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=row1 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=row2 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=row3 type=ram_2p impl=lutram
    ap_uint<12> previous[V];
#pragma HLS ARRAY_PARTITION variable=previous complete
    ap_uint<12> left0=0,left1=0;

    for (int t=0; t<(N+1)*WORDS+1; ++t) {
#pragma HLS PIPELINE II=1
        const int y=t/WORDS;
        const int x=t%WORDS;
        const bool vertical=(y>=2 && y<=N && (y&1)==0);
        const bool flush=(y>=3 && (y&1)!=0 && x==0);
        ap_uint<12> current[V];
#pragma HLS ARRAY_PARTITION variable=current complete
        if (y<=N) {
            const ap_uint<8*V> a=(y>=4)?row0[x]:ap_uint<8*V>(0);
            const ap_uint<8*V> b=(y>=3)?row1[x]:ap_uint<8*V>(0);
            const ap_uint<8*V> c=(y>=2)?row2[x]:ap_uint<8*V>(0);
            const ap_uint<8*V> d=(y>=1)?row3[x]:ap_uint<8*V>(0);
            const ap_uint<8*V> e=(y<N)?input.read():c;
            if (y<N) {
                row0[x]=b; row1[x]=c; row2[x]=d; row3[x]=e;
            }
            if (vertical) {
                for (int p=0; p<V; ++p) {
#pragma HLS UNROLL
                    const ap_uint<12> q0=(y==2)?e.range(8*p+7,8*p):a.range(8*p+7,8*p);
                    const ap_uint<12> q1=(y==2)?d.range(8*p+7,8*p):b.range(8*p+7,8*p);
                    const ap_uint<12> q2=c.range(8*p+7,8*p);
                    const ap_uint<12> q3=d.range(8*p+7,8*p);
                    const ap_uint<12> q4=e.range(8*p+7,8*p);
                    current[p]=q0+(q1<<2)+(q2<<2)+(q2<<1)+(q3<<2)+q4;
                }
            }
        }
        if ((vertical && x>0) || flush) {
            ap_uint<4*V> result=0;
            for (int p=0; p<V/2; ++p) {
#pragma HLS UNROLL
                const int center=2*p;
                const ap_uint<16> a=(p==0)?((x==1 && !flush)?previous[2]:left0):previous[center-2];
                const ap_uint<16> b=(p==0)?((x==1 && !flush)?previous[1]:left1):previous[center-1];
                const ap_uint<16> c=previous[center];
                const ap_uint<16> d=previous[center+1];
                const ap_uint<16> e=(p==V/2-1)?(flush?previous[V-2]:current[0]):previous[center+2];
                const ap_uint<16> sum=a+(b<<2)+(c<<2)+(c<<1)+(d<<2)+e+128;
                result.range(8*p+7,8*p)=sum.range(15,8);
            }
            output.write(result);
        }
        if (vertical) {
            if (x>0) {left0=previous[V-2];left1=previous[V-1];}
            for (int p=0; p<V; ++p) {
#pragma HLS UNROLL
                previous[p]=current[p];
            }
        }
    }
}

static void store_and_forward(hls::stream<ap_uint<32> >& input, gray_pixel* level1,
                              hls::stream<ap_uint<32> >& output) {
#pragma HLS INLINE off
    for (int i=0; i<256; ++i) {
#pragma HLS PIPELINE II=1
        const ap_uint<32> word=input.read();
        for (int p=0; p<4; ++p) {
#pragma HLS UNROLL
            level1[4*i+p]=word.range(8*p+7,8*p);
        }
        output.write(word);
    }
}

static void store_last(hls::stream<ap_uint<16> >& input, gray_pixel* level2) {
#pragma HLS INLINE off
    for (int i=0; i<128; ++i) {
#pragma HLS PIPELINE II=1
        const ap_uint<16> word=input.read();
        level2[2*i]=word.range(7,0);
        level2[2*i+1]=word.range(15,8);
    }
}

static void build(const ap_uint<64>* input, gray_pixel* level0,
                  gray_pixel* level1, gray_pixel* level2) {
#pragma HLS INLINE off
    hls::stream<ap_uint<64> > s0("gauss_l0");
    hls::stream<ap_uint<32> > s1("gauss_l1"),s1f("gauss_l1_forward");
    hls::stream<ap_uint<16> > s2("gauss_l2");
#pragma HLS STREAM variable=s0 depth=32
#pragma HLS STREAM variable=s1 depth=16
#pragma HLS STREAM variable=s1f depth=16
#pragma HLS STREAM variable=s2 depth=16
#pragma HLS DATAFLOW
    read_base(input,level0,s0);
    down<64,8>(s0,s1);
    store_and_forward(s1,level1,s1f);
    down<32,4>(s1f,s2);
    store_last(s2,level2);
}
}

static ap_uint<1> calculate_inverse_matrix(const float A[2][2], float A_inv[2][2]) {
    float det_A = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    if(fabs(det_A) < 1e-10) {
        A_inv[0][0] = 0; A_inv[0][1] = 0;
        A_inv[1][0] = 0; A_inv[1][1] = 0;
        return ap_uint<1>(0);
    }
    A_inv[0][0] =  A[1][1] / det_A;
    A_inv[0][1] = -A[0][1] / det_A;
    A_inv[1][0] = -A[1][0] / det_A;
    A_inv[1][1] =  A[0][0] / det_A;
    return ap_uint<1>(1);
}

static void build_cell_stationary_coefficients(
    const gray_pixel* matrix_A, const gray_pixel* matrix_B,
    int height, int width, flow_data total_flow_u, flow_data total_flow_v,
    coefficient_sum* gxx_out, coefficient_sum* gxy_out, coefficient_sum* gyy_out,
    coefficient_sum cx[4], coefficient_sum cy[4])
{
#pragma HLS INLINE off
    const int center_y = height / 2;
    const int center_x = width / 2;
    const int flow_int_u = (int)total_flow_u;
    const int flow_int_v = (int)total_flow_v;
    const int base_y = center_y - LK_WINDOW_RADIUS - GRAD_KERNEL_RADIUS;
    const int base_x = center_x - LK_WINDOW_RADIUS - GRAD_KERNEL_RADIUS;
    gray_pixel cache_A[15][15];
    gray_pixel cache_B[15][15];
#pragma HLS ARRAY_PARTITION variable=cache_A complete dim=1
#pragma HLS ARRAY_PARTITION variable=cache_B complete dim=1

    for (int k = 0; k < 225; ++k) {
#pragma HLS PIPELINE II=1
        const int r = k / 15;
        const int c = k % 15;
        const int ay = base_y + r;
        const int ax = base_x + c;
        const int by = ay + flow_int_v;
        const int bx = ax + flow_int_u;
        cache_A[r][c] = (ay >= 0 && ay < height && ax >= 0 && ax < width)
            ? matrix_A[ay * width + ax] : (gray_pixel)0;
        cache_B[r][c] = (by >= 0 && by < height && bx >= 0 && bx < width)
            ? matrix_B[by * width + bx] : (gray_pixel)0;
    }

    coefficient_sum gxx = 0, gxy = 0, gyy = 0;
    coefficient_sum cxx0 = 0, cxx1 = 0, cxx2 = 0, cxx3 = 0;
    coefficient_sum cyy0 = 0, cyy1 = 0, cyy2 = 0, cyy3 = 0;
    for (int i = 0; i < LK_WINDOW_SIZE; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=11 max=11
        for (int j = 0; j < LK_WINDOW_SIZE; ++j) {
#pragma HLS PIPELINE II=1
            const int gx = (int)cache_A[i + 2][j]
                         - 8 * (int)cache_A[i + 2][j + 1]
                         + 8 * (int)cache_A[i + 2][j + 3]
                         - (int)cache_A[i + 2][j + 4];
            const int gy = (int)cache_A[i][j + 2]
                         - 8 * (int)cache_A[i + 1][j + 2]
                         + 8 * (int)cache_A[i + 3][j + 2]
                         - (int)cache_A[i + 4][j + 2];
            const Igrad ix = (Igrad)(gx / 12);
            const Igrad iy = (Igrad)(gy / 12);
            const Igrad a = (Igrad)cache_A[i + 2][j + 2];
            const flow_data frac_u = total_flow_u - flow_int_u;
            const flow_data frac_v = total_flow_v - flow_int_v;
            const int interp_x0 = (int)((flow_data)GRAD_KERNEL_RADIUS + frac_u);
            const int interp_y0 = (int)((flow_data)GRAD_KERNEL_RADIUS + frac_v);
            const Igrad b00 = (Igrad)cache_B[i + interp_y0][j + interp_x0];
            const Igrad b01 = (Igrad)cache_B[i + interp_y0][j + interp_x0 + 1];
            const Igrad b10 = (Igrad)cache_B[i + interp_y0 + 1][j + interp_x0];
            const Igrad b11 = (Igrad)cache_B[i + interp_y0 + 1][j + interp_x0 + 1];
            const Igrad q0 = b00 - a;
            const Igrad q1 = b01 - b00;
            const Igrad q2 = b10 - b00;
            const Igrad q3 = b11 - b10 - b01 + b00;
            gxx += (coefficient_sum)ix * ix;
            gxy += (coefficient_sum)ix * iy;
            gyy += (coefficient_sum)iy * iy;
            cxx0 += (coefficient_sum)ix * q0;
            cxx1 += (coefficient_sum)ix * q1;
            cxx2 += (coefficient_sum)ix * q2;
            cxx3 += (coefficient_sum)ix * q3;
            cyy0 += (coefficient_sum)iy * q0;
            cyy1 += (coefficient_sum)iy * q1;
            cyy2 += (coefficient_sum)iy * q2;
            cyy3 += (coefficient_sum)iy * q3;
        }
    }
    *gxx_out = gxx; *gxy_out = gxy; *gyy_out = gyy;
    cx[0] = cxx0; cx[1] = cxx1; cx[2] = cxx2; cx[3] = cxx3;
    cy[0] = cyy0; cy[1] = cyy1; cy[2] = cyy2; cy[3] = cyy3;
}

static void calculate_optical_flow_coefficient_domain(
    const gray_pixel* matrix_A, const gray_pixel* matrix_B,
    int height, int width, int max_iterations, flow_data epsilon,
    flow_data initial_flow_u, flow_data initial_flow_v,
    flow_data* final_flow_u, flow_data* final_flow_v)
{
#pragma HLS INLINE off
    float flow_u = (float)initial_flow_u;
    float flow_v = (float)initial_flow_v;
    bool cell_valid = false;
    int cell_u = 0, cell_v = 0, interp_cell_u = 0, interp_cell_v = 0;
    coefficient_sum gxx = 0, gxy = 0, gyy = 0, cx[4], cy[4];

    for (int iter = 0; iter < max_iterations; ++iter) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_ITERATIONS
        const flow_data fixed_u = (flow_data)flow_u;
        const flow_data fixed_v = (flow_data)flow_v;
        const int next_cell_u = (int)fixed_u;
        const int next_cell_v = (int)fixed_v;
        const flow_data frac_u = fixed_u - next_cell_u;
        const flow_data frac_v = fixed_v - next_cell_v;
        const int next_interp_cell_u = (int)((flow_data)GRAD_KERNEL_RADIUS + frac_u);
        const int next_interp_cell_v = (int)((flow_data)GRAD_KERNEL_RADIUS + frac_v);
        if (!cell_valid || next_cell_u != cell_u || next_cell_v != cell_v ||
            next_interp_cell_u != interp_cell_u || next_interp_cell_v != interp_cell_v) {
            build_cell_stationary_coefficients(matrix_A, matrix_B, height, width,
                                               fixed_u, fixed_v,
                                               &gxx, &gxy, &gyy, cx, cy);
            cell_u = next_cell_u;
            cell_v = next_cell_v;
            interp_cell_u = next_interp_cell_u;
            interp_cell_v = next_interp_cell_v;
            cell_valid = true;
        }
        const flow_data alpha = ((flow_data)GRAD_KERNEL_RADIUS + frac_u) - (flow_data)interp_cell_u;
        const flow_data beta  = ((flow_data)GRAD_KERNEL_RADIUS + frac_v) - (flow_data)interp_cell_v;
        const flow_data alpha_beta = alpha * beta;
        const coefficient_sum bx = cx[0] + (coefficient_sum)alpha * cx[1]
                                 + (coefficient_sum)beta * cx[2]
                                 + (coefficient_sum)alpha_beta * cx[3];
        const coefficient_sum by = cy[0] + (coefficient_sum)alpha * cy[1]
                                 + (coefficient_sum)beta * cy[2]
                                 + (coefficient_sum)alpha_beta * cy[3];
        const float A[2][2] = {{(float)gxx, (float)gxy}, {(float)gxy, (float)gyy}};
        const float b[2] = {(float)bx, (float)by};
        float A_inv[2][2];
        if (calculate_inverse_matrix(A, A_inv) == 0) break;
        const float delta_u = A_inv[0][0] * (-b[0]) + A_inv[0][1] * (-b[1]);
        const float delta_v = A_inv[1][0] * (-b[0]) + A_inv[1][1] * (-b[1]);
        flow_u += delta_u;
        flow_v += delta_v;
        if ((delta_u * delta_u + delta_v * delta_v) < (float)epsilon) break;
    }
    *final_flow_u = (flow_data)flow_u;
    *final_flow_v = (flow_data)flow_v;
}

static void kv260_build_pyramid_burst(
    const ap_uint<64>* input, gray_pixel* level0,
    gray_pixel* level1, gray_pixel* level2)
{
#pragma HLS INLINE off
    gaussian_stream::build(input, level0, level1, level2);
}

static void calculate_pyramid_flow_vec8_coefficient_domain(
    const ap_uint<64>* input_A_wide, const ap_uint<64>* input_B_wide,
    int max_iterations, flow_data epsilon,
    flow_data* final_flow_u, flow_data* final_flow_v)
{
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=calculate_optical_flow_coefficient_domain limit=1
    gray_pixel pyramid_A0[MAX_IMAGE_SIZE], pyramid_B0[MAX_IMAGE_SIZE];
    gray_pixel pyramid_A1[MAX_IMAGE_SIZE], pyramid_B1[MAX_IMAGE_SIZE];
    gray_pixel pyramid_A2[MAX_IMAGE_SIZE], pyramid_B2[MAX_IMAGE_SIZE];
#pragma HLS ARRAY_PARTITION variable=pyramid_A0 cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=pyramid_B0 cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=pyramid_A1 cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=pyramid_B1 cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=pyramid_A2 cyclic factor=8 dim=1
#pragma HLS ARRAY_PARTITION variable=pyramid_B2 cyclic factor=8 dim=1
    kv260_build_pyramid_burst(input_A_wide, pyramid_A0, pyramid_A1, pyramid_A2);
    kv260_build_pyramid_burst(input_B_wide, pyramid_B0, pyramid_B1, pyramid_B2);
    flow_data flow_u = 0, flow_v = 0, u2 = 0, v2 = 0;
    calculate_optical_flow_coefficient_domain(pyramid_A2, pyramid_B2, IMAGE_LEVEL2_HEIGHT, IMAGE_LEVEL2_WIDTH,
                                               max_iterations, epsilon, flow_u, flow_v, &u2, &v2);
    flow_u = u2 * 2; flow_v = v2 * 2;
    flow_data u1 = 0, v1 = 0;
    calculate_optical_flow_coefficient_domain(pyramid_A1, pyramid_B1, IMAGE_LEVEL1_HEIGHT, IMAGE_LEVEL1_WIDTH,
                                               max_iterations, epsilon, flow_u, flow_v, &u1, &v1);
    flow_u = u1 * 2; flow_v = v1 * 2;
    flow_data u0 = 0, v0 = 0;
    calculate_optical_flow_coefficient_domain(pyramid_A0, pyramid_B0, IMAGE_LEVEL0_HEIGHT, IMAGE_LEVEL0_WIDTH,
                                               max_iterations, epsilon, flow_u, flow_v, &u0, &v0);
    *final_flow_u = u0; *final_flow_v = v0;
}

static void calculate_pyramid_flow_vec8_coefficient_domain_packed_lane(
    const ap_uint<64>* input_AB, flow_data* flow_u, flow_data* flow_v,
    int slots, int max_iterations, flow_data epsilon)
{
#pragma HLS INLINE off
    for (int index = 0; index < MAX_FEATURES_PER_FRAME; ++index) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_FEATURES_PER_FRAME
        if (index < slots) {
            const int offset = index * (2 * PATCH_WORDS_64);
            calculate_pyramid_flow_vec8_coefficient_domain(
                input_AB + offset, input_AB + offset + PATCH_WORDS_64,
                max_iterations, epsilon, flow_u + index, flow_v + index);
        }
    }
}

void lk_coeff_triple(
    const ap_uint<64>* input_AB0, flow_data* flow_u0, flow_data* flow_v0,
    const ap_uint<64>* input_AB1, flow_data* flow_u1, flow_data* flow_v1,
    const ap_uint<64>* input_AB2, flow_data* flow_u2, flow_data* flow_v2,
    int num_points, int max_iterations, flow_data epsilon)
{
#pragma HLS INTERFACE m_axi port=input_AB0 offset=slave bundle=gmem0 depth=MAX_PACKED_PATCH_WORDS_PER_LANE
#pragma HLS INTERFACE m_axi port=flow_u0 offset=slave bundle=gmem1 depth=MAX_FEATURE_BATCHES
#pragma HLS INTERFACE m_axi port=flow_v0 offset=slave bundle=gmem1 depth=MAX_FEATURE_BATCHES
#pragma HLS INTERFACE m_axi port=input_AB1 offset=slave bundle=gmem2 depth=MAX_PACKED_PATCH_WORDS_PER_LANE
#pragma HLS INTERFACE m_axi port=flow_u1 offset=slave bundle=gmem3 depth=MAX_FEATURE_BATCHES
#pragma HLS INTERFACE m_axi port=flow_v1 offset=slave bundle=gmem3 depth=MAX_FEATURE_BATCHES
#pragma HLS INTERFACE m_axi port=input_AB2 offset=slave bundle=gmem4 depth=MAX_PACKED_PATCH_WORDS_PER_LANE
#pragma HLS INTERFACE m_axi port=flow_u2 offset=slave bundle=gmem5 depth=MAX_FEATURE_BATCHES
#pragma HLS INTERFACE m_axi port=flow_v2 offset=slave bundle=gmem5 depth=MAX_FEATURE_BATCHES
#pragma HLS INTERFACE s_axilite port=input_AB0 bundle=control
#pragma HLS INTERFACE s_axilite port=flow_u0 bundle=control
#pragma HLS INTERFACE s_axilite port=flow_v0 bundle=control
#pragma HLS INTERFACE s_axilite port=input_AB1 bundle=control
#pragma HLS INTERFACE s_axilite port=flow_u1 bundle=control
#pragma HLS INTERFACE s_axilite port=flow_v1 bundle=control
#pragma HLS INTERFACE s_axilite port=input_AB2 bundle=control
#pragma HLS INTERFACE s_axilite port=flow_u2 bundle=control
#pragma HLS INTERFACE s_axilite port=flow_v2 bundle=control
#pragma HLS INTERFACE s_axilite port=num_points bundle=control
#pragma HLS INTERFACE s_axilite port=max_iterations bundle=control
#pragma HLS INTERFACE s_axilite port=epsilon bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INLINE off
#pragma HLS ALLOCATION function instances=calculate_pyramid_flow_vec8_coefficient_domain limit=3
    int slots = (num_points + 2) / 3;
    if (slots < 0) slots = 0;
    if (slots > MAX_FEATURE_BATCHES) slots = MAX_FEATURE_BATCHES;
#pragma HLS DATAFLOW
    calculate_pyramid_flow_vec8_coefficient_domain_packed_lane(input_AB0, flow_u0, flow_v0, slots, max_iterations, epsilon);
    calculate_pyramid_flow_vec8_coefficient_domain_packed_lane(input_AB1, flow_u1, flow_v1, slots, max_iterations, epsilon);
    calculate_pyramid_flow_vec8_coefficient_domain_packed_lane(input_AB2, flow_u2, flow_v2, slots, max_iterations, epsilon);
}
