import warp as wp


@wp.func
def compute_cov3d_world(quat: wp.quat, scale: wp.vec3):
    """
    Compute 3D covariance matrix in world space from rotation and scale.
    
    Formula: Σ = R * diag(s²) * R^T
    where R is rotation matrix from quaternion, s is scale vector.
    This represents an ellipsoid with axes aligned to rotation, scaled by s.
    """
    R = wp.quat_to_matrix(quat)  # Rotation matrix from quaternion
    S2 = wp.cw_mul(scale, scale)   # Element-wise square: [sx², sy², sz²]
    return R @ wp.diag(S2) @ wp.transpose(R)  # R * diag(s²) * R^T


@wp.func
def compute_cov2d_screen(
    mean_camera: wp.vec3,
    cov3d_camera: wp.mat33,
    K: wp.mat33,
    tan_half_fov_x: wp.float32,
    tan_half_fov_y: wp.float32,
    width: int,
    height: int,
) -> wp.mat22:
    fx = K[0, 0]  # Focal length in x
    fy = K[1, 1]  # Focal length in y
    cx = K[0, 2]  # Principal point x
    cy = K[1, 2]  # Principal point y

    z = mean_camera[2]
    z_inv = 1.0 / z
    z_inv_2 = z_inv * z_inv

    x_max = (wp.float32(width) - cx) / fx + 0.3 * tan_half_fov_x
    x_min = (cx - 0.3 * tan_half_fov_x) / fx
    y_max = (wp.float32(height) - cy) / fy + 0.3 * tan_half_fov_y
    y_min = (cy - 0.3 * tan_half_fov_y) / fy

    x = mean_camera[0]
    y = mean_camera[1]
    # avoid huge cov2d caused by small z
    tx = z * wp.clamp(x * z_inv, -x_min, x_max)
    ty = z * wp.clamp(y * z_inv, -y_min, y_max)

    # Jacobian rows for perspective projection:
    # u = cx + fx * x / z  =>  ∂u/∂x = fx/z,  ∂u/∂y = 0,  ∂u/∂z = -fx*x/z²
    # v = cy + fy * y / z  =>  ∂v/∂x = 0,     ∂v/∂y = fy/z,  ∂v/∂z = -fy*y/z²
    J0 = wp.vec3(fx * z_inv, 0.0, -fx * tx * z_inv_2)  # Row 0: [∂u/∂x, ∂u/∂y, ∂u/∂z]
    J1 = wp.vec3(0.0, fy * z_inv, -fy * ty * z_inv_2)  # Row 1: [∂v/∂x, ∂v/∂y, ∂v/∂z]
    
    # Compute J @ Σ_3d (2x3 @ 3x3 = 2x3)
    J_cov_0 = J0 @ cov3d_camera
    J_cov_1 = J1 @ cov3d_camera
    
    # Compute (J @ Σ_3d) @ J^T (2x3 @ 3x2 = 2x2)
    # Result is symmetric 2x2 covariance matrix in screen space
    cov2d = wp.mat22(
        wp.dot(J_cov_0, J0), wp.dot(J_cov_0, J1),
        wp.dot(J_cov_1, J0), wp.dot(J_cov_1, J1),
    )
    # Ensure symmetry (numerical stability)
    return 0.5 * (cov2d + wp.transpose(cov2d))


@wp.func
def camera2screen(mean_camera: wp.vec3, K: wp.mat33) -> wp.vec2:
    """
    Project 3D point from camera space to 2D screen coordinates.
    
    Perspective projection:
        u = fx * x / z + cx
        v = fy * y / z + cy
    
    Note: v uses negative y to account for bottom-left origin convention.
    """
    fx = K[0, 0]  # Focal length in x
    fy = K[1, 1]  # Focal length in y
    cx = K[0, 2]  # Principal point x
    cy = K[1, 2]  # Principal point y
    
    x = mean_camera[0]
    y = mean_camera[1]
    z = mean_camera[2]
    
    u = cx + fx * x / z
    v = cy + fy * y / z
    return wp.vec2(u, v)


@wp.func
def eigvals22(A: wp.mat22) -> wp.vec2:
    a = A[0, 0]
    b = A[0, 1]
    c = A[1, 0]
    
    disc = wp.sqrt((a - c) * (a - c) + 4.0 * b*b)
    lambda1 = 0.5 * ((a + c) + disc)
    lambda2 = 0.5 * ((a + c) - disc)
    return wp.vec2(lambda1, lambda2)


@wp.func
def compute_conics(cov2d_screen: wp.mat22) -> wp.vec3:
    """
    Compute conic parameters from 2D covariance matrix.
    
    Conic parameters represent the inverse covariance matrix Σ⁻¹, which is used
    to evaluate the Gaussian: exp(-0.5 * (x - μ)ᵀ Σ⁻¹ (x - μ))
    
    For symmetric 2x2 matrix [a b; b d], the inverse is:
        Σ⁻¹ = (1/det) * [d -b; -b a]
    
    Returns: vec3 storing upper triangular part [inv_a, inv_b, inv_d]
            representing matrix [inv_a inv_b; inv_b inv_d]
    """
    a = cov2d_screen[0, 0]
    b = cov2d_screen[0, 1]  # Off-diagonal (symmetric: b == c)
    c = cov2d_screen[1, 0]
    d = cov2d_screen[1, 1]
    
    det = a * d - b * c     # Determinant
    det_inv = 1.0 / det     # Inverse determinant
    
    # Compute inverse matrix (symmetric, so b == c)
    # Σ⁻¹ = (1/det) * [d -b; -b a]
    inv_a = d * det_inv     # Top-left element
    inv_b = -b * det_inv    # Off-diagonal element
    inv_d = a * det_inv     # Bottom-right element
    
    # Store upper triangular part as vec3: [a, b, d]
    # Represents symmetric matrix [a b; b d]
    return wp.vec3(inv_a, inv_b, inv_d)


@wp.func
def evaluate_gaussian(xy: wp.vec2, conics: wp.vec3) -> wp.float32:
    """
    Evaluate 2D Gaussian function at point xy.
    
    Formula: exp(-0.5 * (xy - μ)ᵀ Σ⁻¹ (xy - μ))
    where μ = 0 (evaluated at center), so: exp(-0.5 * xyᵀ Σ⁻¹ xy)
    
    Conics stores Σ⁻¹ as [a, b, d] representing matrix [a b; b d]
    
    Quadratic form expansion:
        xyᵀ [a b; b d] xy = a*x² + 2*b*x*y + d*y²
    """
    # Extract conic parameters (inverse covariance matrix elements)
    a = conics[0]  # Top-left of Σ⁻¹
    b = conics[1]  # Off-diagonal of Σ⁻¹
    d = conics[2]  # Bottom-right of Σ⁻¹
    
    x = xy[0]
    y = xy[1]
    
    # Compute quadratic form: xyᵀ Σ⁻¹ xy = a*x² + 2*b*x*y + d*y²
    power = a * x * x + 2.0 * b * x * y + d * y * y
    
    # Gaussian: exp(-0.5 * power)
    return wp.exp(-0.5 * power)


# Spherical harmonics constants matching gsplat CUDA implementation exactly
SH_C0 = 0.2820947917738781
SH_C1 = 0.48860251190292
SH_C2_0 = 0.5462742152960395  # for fS1 (2xy)
SH_C2_1 = -1.092548430592079  # for fTmp0B * y (yz term)
SH_C2_2_0 = 0.9461746957575601  # coefficient for z²
SH_C2_2_1 = 0.3153915652525201  # constant term
SH_C2_3 = -1.092548430592079  # for fTmp0B * x (xz term)
SH_C2_4 = 0.5462742152960395  # for fC1 (x²-y²)
SH_C3_0 = -0.5900435899266435  # for fS2
SH_C3_1 = 1.445305721320277  # for fTmp1B * fS1
SH_C3_2 = -2.285228997322329  # for fTmp0C coefficient
SH_C3_3 = 0.4570457994644658  # for fTmp0C constant
SH_C3_4 = 1.865881662950577  # for pSH12 coefficient
SH_C3_5 = 1.119528997770346  # for pSH12 constant
SH_C3_6 = -0.5900435899266435  # for fC2

def make_evaluate_sh(sh_degree: int):
    """
    Factory function to create a spherical harmonics (SH) evaluation function.
    
    Spherical harmonics represent view-dependent color as a function of viewing direction.
    Each Gaussian has SH coefficients that are evaluated based on the view direction.
    
    SH basis functions Y_l^m are evaluated up to degree sh_degree (typically 0-3).
    Number of coefficients: (sh_degree + 1)²
        - Degree 0: 1 coefficient  (constant)
        - Degree 1: 4 coefficients (1 + 3)
        - Degree 2: 9 coefficients (1 + 3 + 5)
        - Degree 3: 16 coefficients (1 + 3 + 5 + 7)
    
    Returns a Warp function that evaluates SH for a given view direction.
    """
    @wp.func
    def evaluate_sh(
        view_direction: wp.vec3,
        sh_coeffs: wp.array(dtype=wp.vec3),
    )-> wp.vec3:
        """
        Evaluate spherical harmonics to compute view-dependent RGB color.
        
        Formula: color = Σ_{l=0}^{sh_degree} Σ_{m=-l}^{l} c_l^m * Y_l^m(direction)
        where c_l^m are SH coefficients and Y_l^m are SH basis functions.
        
        The result is passed through sigmoid activation to ensure valid [0, 1] color range.
        """
        # already normalized
        x = view_direction[0]
        y = view_direction[1]
        z = view_direction[2]
                
        # Degree 0: Constant term (ambient color)
        # Y_0^0 = 1/√(4π) ≈ 0.2820947917738781
        result = sh_coeffs[0] * SH_C0
        
        # Degree 1: Linear terms (matching gsplat CUDA exactly)
        # Line 39-40: -y * coeffs[1] + z * coeffs[2] - x * coeffs[3]
        if wp.static(sh_degree) >= 1:
            result += SH_C1 * (-y * sh_coeffs[1] + z * sh_coeffs[2] - x * sh_coeffs[3])
        
            # Degree 2: Quadratic terms (matching gsplat CUDA exactly)
            # Lines 41-55: Using intermediate variables fTmp0B, fC1, fS1, pSH4-8
            if wp.static(sh_degree) >= 2:
                z2 = z * z
                fTmp0B = SH_C2_1 * z  # -1.092548430592079 * z
                fC1 = x * x - y * y
                fS1 = 2.0 * x * y
                pSH6 = SH_C2_2_0 * z2 - SH_C2_2_1  # 0.9461746957575601 * z² - 0.3153915652525201
                pSH7 = fTmp0B * x
                pSH5 = fTmp0B * y
                pSH8 = SH_C2_4 * fC1  # 0.5462742152960395 * (x² - y²)
                pSH4 = SH_C2_0 * fS1  # 0.5462742152960395 * 2 * x * y
                
                result += pSH4 * sh_coeffs[4] + pSH5 * sh_coeffs[5] + pSH6 * sh_coeffs[6] + \
                          pSH7 * sh_coeffs[7] + pSH8 * sh_coeffs[8]
            
                # Degree 3: Cubic terms (matching gsplat CUDA exactly)
                # Lines 56-74: Using intermediate variables fTmp0C, fTmp1B, fC2, fS2, pSH9-15
                if wp.static(sh_degree) >= 3:
                    fTmp0C = SH_C3_2 * z2 + SH_C3_3  # -2.285228997322329 * z² + 0.4570457994644658
                    fTmp1B = SH_C3_1 * z  # 1.445305721320277 * z
                    fC2 = x * fC1 - y * fS1
                    fS2 = x * fS1 + y * fC1
                    pSH12 = z * (SH_C3_4 * z2 - SH_C3_5)  # z * (1.865881662950577 * z² - 1.119528997770346)
                    pSH13 = fTmp0C * x
                    pSH11 = fTmp0C * y
                    pSH14 = fTmp1B * fC1
                    pSH10 = fTmp1B * fS1
                    pSH15 = SH_C3_6 * fC2  # -0.5900435899266435 * fC2
                    pSH9 = SH_C3_0 * fS2   # -0.5900435899266435 * fS2
                    
                    result += pSH9 * sh_coeffs[9] + pSH10 * sh_coeffs[10] + pSH11 * sh_coeffs[11] + \
                              pSH12 * sh_coeffs[12] + pSH13 * sh_coeffs[13] + pSH14 * sh_coeffs[14] + \
                              pSH15 * sh_coeffs[15]
        
        return result
    
    return evaluate_sh

