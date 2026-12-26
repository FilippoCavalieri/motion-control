import numpy as np
from simulation import Simulation
import pid
import purepursuit
import stanley
import mpc
import cubic_spline_planner
import math
from enum import Enum
from plotting_utils import plot_trajectory, plot_comparison, plot_lateral_force

class LateralController(Enum):
    NONE = 0
    PURE_PURSUIT = 1
    STANLEY = 2
    MPC = 3

DEBUG = False
DEBUG_STEPS = 50

LONG_TUNING = False
LATERAL_TUNING = False
LONG_TUNING_FILENAME = 'tuning/longitudinal/25.txt'
LATERAL_TUNING_FILENAME = 'tuning/lateral/stanley/23.txt'

PLOTS_FILENAMES_ROOT = 'plots/es3/25/mpc/'

# Control reference
TARGET_SPEED = 25.0

LATERAL_CONTROLLER = LateralController.MPC


PID_GAINS = {
    'kp' : 25.0,
    'ki' : 0.00,
    'kd' : 0.00
}
ANTI_WINDUP_GAIN = 0.1


PP_K_VEL = 0.05
PP_K_CURV = 0.002
PP_BASE_LOOKAHEAD = 0.75

STANLEY_K = 10.0
STANLEY_HEADING_ERROR_WEIGHT = 1.0
STANLEY_CROSS_TRACK_ERROR_WEIGHT = 1.0

X_ERROR_WEIGHT = 100.0
Y_ERROR_WEIGHT = 100.0
HEADING_ERROR_WEIGHT = 10.0
CONTROL_RATE_WEIGHT = 100.0
CONTROL_EFFORT_WEIGHT = 1000.0


sim_time_configs = {
    '10.0' : 175.0,
    '15.0' : 140.0,
    '20.0' : 105.0,
    '23.0' : 90.0,
    '25.0' : 90.0,
    '28.0' : 80.0,
    '30.0' : 78.0,
}

# Simulation parameters
dt = 0.05         # Time step (s)
ax = 0.0            # Longitudinal acceleration (m/s^2)
steer = 0.0      # Steering angle (rad)
sim_time = sim_time_configs[str(TARGET_SPEED)]      # Simulation duration in seconds
steps = int(sim_time / dt)  # Simulation steps (30 seconds)

# Vehicle parameters
lf = 1.156          # Distance from COG to front axle (m)
lr = 1.42           # Distance from COG to rear axle (m)
wheelbase = lf + lr
mass = 1200         # Vehicle mass (kg)
Iz = 1792           # Yaw moment of inertia (kg*m^2)
max_steer = 3.14  # Maximum steering angle in radians


def load_path(file_path):
    xs = []
    ys = []
    with open(file_path, "r") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith('#'):  # Salta righe vuote o commenti
                continue
                
            parts = [p.strip() for p in line.split(',')]
            if len(parts) != 2:
                print(f"Riga {i} malformata: {repr(line)}")
                continue
                
            try:
                xs.append(float(parts[0]))
                ys.append(float(parts[1]))
            except ValueError as e:
                print(f"Riga {i} non numerica: {parts} -> {e}")
                continue
                
    print(f"Caricati {len(xs)} punti validi")
    return xs, ys

# Load path and create a spline
xs, ys = load_path("oval_trj.txt")
path_spline = cubic_spline_planner.Spline2D(xs, ys)


def write_single_output(filename, results):
    with open(filename, 'w') as f:
        for _ in results:
            f.write(f"{_}\n")



def compute_longitudinal_control_metrics(longitudinal_velocities, target_speed, tolerance=0.01):
    settling_time = None
    mean_deviation = None
    longitudinal_velocities = np.array(longitudinal_velocities)
    lower_bound = target_speed * (1 - tolerance)
    upper_bound = target_speed * (1 + tolerance)
    is_within_band = (longitudinal_velocities >= lower_bound) & (longitudinal_velocities <= upper_bound)
    within_band_indexes = np.where((longitudinal_velocities >= lower_bound) & (longitudinal_velocities <= upper_bound))[0]
    for idx in within_band_indexes:
        if np.all(is_within_band[idx:]):
            settling_time = int(idx)
            break
    
    asymptotic_error = float(abs(target_speed - np.mean(longitudinal_velocities[-20:])))
    return settling_time, asymptotic_error

def compute_lateral_control_metrics(lateral_errors):
    # removing first 50 errors to ignore initial transient
    lateral_errors = lateral_errors[50:]
    sum_squared_error = sum([err**2 for err in lateral_errors])
    return sum_squared_error


def write_pid_tuning_file(filename, settling_time, asyntotic_error): 
    with open(filename, 'a') as f:
        f.write(f"Kp: {PID_GAINS['kp']}, Ki: {PID_GAINS['ki']}, Kd: {PID_GAINS['kd']}\n")
        f.write(f"Settling Time: {settling_time}\n")
        f.write(f"Asyntotic Error: {asyntotic_error}\n")
        f.write("-------------------------\n")  

def write_lateral_tuning_file(filename, sum_squared_error):
    with open(filename, 'a') as f:
        if LATERAL_CONTROLLER == LateralController.PURE_PURSUIT:
            f.write(f"k_vel: {PP_K_VEL}, k_curv: {PP_K_CURV}, base_lookahead: {PP_BASE_LOOKAHEAD}\n")
        elif LATERAL_CONTROLLER == LateralController.STANLEY:
            f.write(f"k_stanley: {STANLEY_K}, heading_error_weight: {STANLEY_HEADING_ERROR_WEIGHT}, cross_track_error_weight: {STANLEY_CROSS_TRACK_ERROR_WEIGHT}\n")
        elif LATERAL_CONTROLLER == LateralController.MPC:
            f.write(f"x_error_weight: {X_ERROR_WEIGHT}, y_error_weight: {Y_ERROR_WEIGHT}, heading_error_weight: {HEADING_ERROR_WEIGHT}, control_effort_weight: {CONTROL_EFFORT_WEIGHT}\n")
        f.write(f"Sum of Squared Errors: {sum_squared_error}\n")
        f.write("-------------------------\n")


# Create instance of PID for Longitudinal Control
long_control_pid = pid.PIDController(**PID_GAINS, output_limits=(-2, 2), anti_windup_gain=ANTI_WINDUP_GAIN)


def lateral_error_calc(trg, pose, yaw):
    dx = trg[0] - pose[0]
    dy = trg[1] - pose[1]

    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)

    x_local =  cos_y * dx + sin_y * dy
    y_local = -sin_y * dx + cos_y * dy

    return [x_local, y_local]


# Create instances of PurePursuit, Stanley and MPC for Lateral Control
if LATERAL_CONTROLLER == LateralController.PURE_PURSUIT:
    k_vel_pp = PP_K_VEL  # Speed proportional gain for Pure Pursuit
    k_curv_pp = PP_K_CURV   # Curvature proportional gain for Pure Pursuit
    base_look_ahead = PP_BASE_LOOKAHEAD  # Minimum look-ahead distance for Pure Pursuit
    pp_controller = purepursuit.PurePursuitController(wheelbase, max_steer)
elif LATERAL_CONTROLLER == LateralController.STANLEY:
    k_stanley = STANLEY_K  # Gain for cross-track error for Stanley
    heading_error_weight = STANLEY_HEADING_ERROR_WEIGHT
    cross_track_error_weight = STANLEY_CROSS_TRACK_ERROR_WEIGHT
    stanley_controller = stanley.StanleyController(k_stanley, lf, max_steer, heading_error_weight, cross_track_error_weight)
elif LATERAL_CONTROLLER == LateralController.MPC:
    x_error_weight = X_ERROR_WEIGHT
    y_error_weight = Y_ERROR_WEIGHT
    heading_error_weight = HEADING_ERROR_WEIGHT
    control_rate_weight = CONTROL_RATE_WEIGHT
    control_effort_weight = CONTROL_EFFORT_WEIGHT
    mpc.casadi_model()



def run_simulation(ax, steer, dt, integrator, model, steps):
    """ Run a simulation with the given parameters and return all states. """

    # Initialize the simulation
    sim = Simulation(lf, lr, mass, Iz, dt, vx0=0.001, integrator=integrator, model=model)

    # Storage for state variables and slip angles
    x_vals, y_vals, theta_vals, vx_vals, vy_vals, r_vals = [], [], [], [], [], []
    alpha_f_vals, alpha_r_vals = [], []  # Slip angles
    Fy_f_vals = []
    steer_vals = []
    ax_vals = []
    side_slip_vals = []
    lateral_error_vals = []
    velocity_error_vals = []

    if DEBUG:
        steps = DEBUG_STEPS

    for step in range(steps):
    
        # Print time
        # print("Time:", step*dt)

        # Calculate ax to track speed
        ax = long_control_pid.compute(TARGET_SPEED, sim.vx, dt) # Exercise 1
        

        # Update current frenet-frame position in the spline
        # aka longitudinal position and lateral error
        current_position = sim.x, sim.y
        current_pose = sim.x, sim.y, sim.theta
        path_spline.update_current_s(current_position)

        # get current position projected on the path/spline
        position_projected = list(path_spline.calc_position(path_spline.cur_s))
        lateral_error = lateral_error_calc(position_projected, current_position, sim.theta)

        if(LATERAL_CONTROLLER == LateralController.NONE and sim.x >= 500.0):
            print("Time:", step*dt)
            print("Reached the end of the straight line... ending the simulation")
            break

        if(abs(lateral_error[1]) > 1.0):
            print("Time:", step*dt)
            print("Lateral error is higher than 1.0... ending the simulation")
            print("Lateral error: ", lateral_error[1])
            break


        if LATERAL_CONTROLLER == LateralController.PURE_PURSUIT:
            curvature = path_spline.calc_curvature(path_spline.cur_s)
            Lf = base_look_ahead + k_vel_pp * sim.vx + k_curv_pp / max(0.01, abs(curvature))

            # get target position along the path
            target_s = path_spline.cur_s + Lf
            target = list(path_spline.calc_position(target_s))
            # Adjust CoG position to the rear axle position for Pure Pursuit
            pp_position = [current_position[0] - lr * math.cos(sim.theta), current_position[1] - lr * math.sin(sim.theta)]
            local_target = lateral_error_calc(target, pp_position, 0)
            steer = pp_controller.compute_steering_angle(local_target, sim.theta, Lf)
            
        elif LATERAL_CONTROLLER == LateralController.STANLEY:
            target = [position_projected[0], position_projected[1], path_spline.calc_yaw(path_spline.cur_s)]
            steer = stanley_controller.compute_steering_angle(current_pose, target, sim.vx)

        elif LATERAL_CONTROLLER == LateralController.MPC:
            # get future horizon targets poses
            targets = [ ]
            s_pos = path_spline.cur_s
            for i in range(mpc.N):
                step_increment = (sim.vx)*dt
                target = path_spline.calc_position(s_pos)
                target_yaw = path_spline.calc_yaw(s_pos)
                target = [ target[0], target[1], target_yaw ]
                targets.append(target)
                s_pos += step_increment

            steer = float(mpc.opt_step(targets, sim, x_error_weight, y_error_weight, heading_error_weight, control_rate_weight, control_effort_weight))

        if DEBUG and (step >= (steps - 70)):
            #Debugging lateral controller
            with open('debug_pp.txt', 'a') as f:
                f.write("Step: {}\n".format(step))
                f.write("Steering angle: {}\n".format(steer))
                f.write("Local target (vehicle frame): {}\n".format([float(local_target[0]), float(local_target[1])]))
                f.write("Heading: {}\n".format(sim.theta))
                f.write("Lf: {}\n".format(Lf))
                f.write("--------------------------\n")
                if(step == (steps - 1)):
                    f.write("\n\n\n")
        

        # Make one step simulation via model integration
        sim.integrate(ax, steer)
        
        # Append each state to corresponding list
        x_vals.append(sim.x)
        y_vals.append(sim.y)
        theta_vals.append(sim.theta)
        vx_vals.append(sim.vx)
        vy_vals.append(sim.vy)
        r_vals.append(sim.r)
        alpha_f_vals.append(sim.alpha_f)
        alpha_r_vals.append(sim.alpha_r)
        Fy_f_vals.append(sim.Fy_f)
        steer_vals.append(steer)
        ax_vals.append(ax)
        side_slip_vals.append(sim.side_slip_angle())
        lateral_error_vals.append(lateral_error[1])
        velocity_error_vals.append(abs(TARGET_SPEED - sim.vx))

    return x_vals, y_vals, theta_vals, vx_vals, vy_vals, r_vals, alpha_f_vals, alpha_r_vals, Fy_f_vals, steer_vals, ax_vals, side_slip_vals, lateral_error_vals, velocity_error_vals


def main():

    # List of configurations
    configs = [
        ("rk4", "nonlinear"),
    ]
   
    # Run each simulation and store the results
    all_results = []
    actual_state = []
    labels = []
    for integrator, model in configs:
        actual_state = run_simulation(ax, steer, dt, integrator, model, steps)
        all_results.append(actual_state)
        labels.append(f"{integrator.capitalize()} - {model.capitalize()}")

    # Separate each state for plotting
    x_results = [result[0] for result in all_results]
    y_results = [result[1] for result in all_results]
    theta_results = [result[2] for result in all_results]
    vx_results = [result[3] for result in all_results]
    vy_results = [result[4] for result in all_results]
    r_results = [result[5] for result in all_results]
    alpha_f_results = [result[6] for result in all_results]
    alpha_r_results = [result[7] for result in all_results]
    F_y_f_results = [result[8] for result in all_results]
    steer_results = [result[9] for result in all_results]
    ax_results = [result[10] for result in all_results]
    side_slip_results = [result[11] for result in all_results]
    lateral_error_results = [result[12] for result in all_results]
    velocity_error_results = [result[13] for result in all_results]

    settling_time, asyntotic_error = compute_longitudinal_control_metrics(vx_results[0], TARGET_SPEED)
    sum_squared_error = compute_lateral_control_metrics(lateral_error_results[0])

    # Plot comparisons for each state variable
    plot_trajectory(x_results, y_results, labels, path_spline, PLOTS_FILENAMES_ROOT + 'trajectory.png')
    plot_comparison(theta_results, labels, "Heading Angle", "Time Step", "Heading Angle (rad)", PLOTS_FILENAMES_ROOT + 'heading_angle.png')
    plot_comparison(vx_results, labels, "Longitudinal Velocity", "Time Step", "Velocity (m/s)", PLOTS_FILENAMES_ROOT + 'longitudinal_velocity.png' ,TARGET_SPEED)
    plot_comparison(vy_results, labels, "Lateral Velocity", "Time Step", "Lateral Velocity (m/s)", PLOTS_FILENAMES_ROOT + 'lateral_velocity.png')
    plot_comparison(r_results, labels, "Yaw Rate", "Time Step", "Yaw Rate (rad/s)", PLOTS_FILENAMES_ROOT + 'yaw.png')
    plot_comparison(alpha_f_results, labels, "Front Slip Angle", "Time Step", "Slip Angle (rad) - Front", PLOTS_FILENAMES_ROOT + 'front_slip_angle.png')
    plot_comparison(alpha_r_results, labels, "Rear Slip Angle", "Time Step", "Slip Angle (rad) - Rear", PLOTS_FILENAMES_ROOT + 'rear_slip_angle.png')
    plot_lateral_force(F_y_f_results, alpha_f_results, labels, PLOTS_FILENAMES_ROOT + 'lateral_forces.png')
    plot_comparison(steer_results, labels, "Steering Angle", "Time Step", "Steering Angle (rad)", PLOTS_FILENAMES_ROOT + 'steering_angle.png')
    plot_comparison(ax_results, labels, "Longitudinal Acceleration", "Time Step", "Longitudinal Acceleration (m/s²)", PLOTS_FILENAMES_ROOT + 'longitudinal_acceleration.png')
    plot_comparison(side_slip_results, labels, "Side Slip Angle", "Time Step", "Side Slip Angle (rad)", PLOTS_FILENAMES_ROOT + 'side_slip_angle.png')
    plot_comparison(lateral_error_results, labels, "Lateral Error", "Time Step", "Lateral Error (m)", PLOTS_FILENAMES_ROOT + 'lateral_error.png')
    plot_comparison(velocity_error_results, labels, "Velocity Error", "Time Step", "Velocity Error (m/s)", PLOTS_FILENAMES_ROOT + 'velocity_error.png')    
    
    if LONG_TUNING:
        write_pid_tuning_file(LONG_TUNING_FILENAME, settling_time, asyntotic_error)
    if LATERAL_TUNING:
        write_lateral_tuning_file(LATERAL_TUNING_FILENAME, sum_squared_error)

if __name__ == "__main__":
    main()
