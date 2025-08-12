import numpy as np 
from scipy.spatial import cKDTree

def rigid_transformation(x_ref, y_ref, x_meas, y_meas, x_fine_ref, y_fine_ref, x_fine_meas, y_fine_meas):
    """
    Rigid transformation point to point to align measured data to reference data (raw and spline)
    using ICP and Kabsch algorithms
    

    Parameters:
    - x_ref, y_ref: arrays of reference raw points 
    - x_meas, y_meas: arrays of measured raw points
    - x_fine_ref, y_fine_ref: arrays of reference spline points 
    - x_fine_meas, y_fine_meas: arrays of measured spline points

    Returns:
    - x_meas_aligned, y_meas_aligned: aligned measured raw points
    - x_fine_meas_aligned, y_fine_meas_aligned: aligned measured spline points

    """
     
    # x and y  to Nx2 arrays of 2D points
    ref = np.vstack((x_ref, y_ref)).T
    meas = np.vstack((x_meas, y_meas)).T
    ref_spline = np.vstack((x_fine_ref, y_fine_ref)).T
    meas_spline = np.vstack((x_fine_meas, y_fine_meas)).T

    # Apply ICP 
    meas_aligned = run_icp(meas, ref)
    meas_spline_aligned = run_icp(meas_spline, ref_spline)

    # Aligned data
    x_meas, y_meas = meas_aligned[:, 0], meas_aligned[:, 1]
    x_fine_meas, y_fine_meas = meas_spline_aligned[:, 0], meas_spline_aligned[:, 1]
    
    return x_meas, y_meas, x_fine_meas, y_fine_meas

#Kabsh algorithm to find the best rotation and translation
def kabsch_algorithm(P, Q):
    
    """
    Compute the best rotation matrix and translation vector to align P to Q

    Parameters:
    - P: Nx2 array of source points
    - Q: Nx2 array of target points

    Returns:
    - R: 2x2 rotation matrix
    - t: 2x1 translation vector
    """
    #Centroids of P and Q sets
    P_mean = np.mean(P, axis=0)
    Q_mean = np.mean(Q, axis=0)

    #Center the points
    P_centered = P - P_mean
    Q_centered = Q - Q_mean

    #Covariance matrix
    H = P_centered.T @ Q_centered
    
    #SVD
    U, S, Vt = np.linalg.svd(H)
    
    #Rotation matrix
    R = Vt.T @ U.T

    #Correction for proper rotation
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    #Translation vector
    t = Q_mean - R @ P_mean
    return R, t
    
#ICP algorithm
def run_icp(source_points, target_points, max_iterations=50, tolerance=1e-10):
    """
    Iterative Closest Point (ICP) algorithm to rigidly align source points to target points.

   Parameters:
   - source_points: Nx2 array of points to align
   - target_points: Nx2 array of reference points
   - max_iterations: maximum number of ICP iterations
   - tolerance: convergence threshold based on change in error

   Returns:
   - src: aligned source points after ICP convergence
   """
    src = np.copy(source_points)
    prev_std = float('inf')

    for i in range(max_iterations):
        tree = cKDTree(target_points)
        distances, indices = tree.query(src)
        matched_target = target_points[indices]

        # Apply Kabsch 
        R, t = kabsch_algorithm(src, matched_target)
        
        #Apply transformation to source points
        src = (R @ src.T).T + t

        std_error = np.std(distances)
        
        #Check std and stop if it's below tolerance
        if np.abs(prev_std - std_error) < tolerance:
            break
        prev_std = std_error
    

    return src


    