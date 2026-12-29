import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import MDSplus as mds
from pathlib import Path
import h5py
import os
import re
#============================================================================================#
# for single shot 
def Triple_Probe_data_pull(shot_number):
    tree = mds.Tree("wham" , shot_number)
    
    Ch_01 = f"raw.TRIPRO_SCOPE.CH_01.SIGNAL"
    Ch_02 = f"raw.TRIPRO_SCOPE.CH_02.SIGNAL"
    Ch_03 = f"raw.TRIPRO_SCOPE.CH_03.SIGNAL"
    Ch_04 = f"raw.TRIPRO_SCOPE.CH_04.SIGNAL"

    Ch2_signal_raw = tree.getNode(Ch_02).getData().data() # JS Current in voltage
    Ch2_time = tree.getNode(Ch_02).dim_of().data() * 1000 # convert to ms

    Ch3_signal_raw = tree.getNode(Ch_03).getData().data() # Temperature in voltage
    Ch3_time = tree.getNode(Ch_03).dim_of().data() * 1000 # convert to ms

    Ch4_signal_raw = tree.getNode(Ch_04).getData().data() # Floating Voltage
    Ch4_time = tree.getNode(Ch_04).dim_of().data() * 1000 # convert to ms
    
    Ch1_signal_raw = tree.getNode(Ch_01).getData().data() # Trigger signal
    Ch1_time = tree.getNode(Ch_01).dim_of().data() * 1000 # convert to ms

    return Ch1_signal_raw, Ch1_time, Ch2_signal_raw, Ch2_time , Ch3_signal_raw, Ch4_signal_raw
#=============================================================================================#

def outputs(Ch2_signal, Ch3_signal, Ch4_signal, Rj1):
    Rj1 = Rj1 # Ohm Variable Resistor
    R1 = 100000 # Ohm
    R2 = 5000 # Ohm
        
    current = ( Ch2_signal/Rj1) # units (A)
    
    ## Floating Voltage ##

    V_float = ( Ch4_signal * 51) # Voltage across 50 Ohm resistor
        
    volt_divider =  (R1 + R2) / R2 # voltage divider ratio for 100k + 5k/ 5k resistor
    temperature = (( Ch3_signal * volt_divider))/ np.log(2) # convert from eV

    return current, temperature, V_float 

def Density_calculation(current, temperature):
    density = []
    
    # calculate density
    # n = (2* I ) / (e * A * sqrt(Te / mi)) # density [m^3]
    # A = area of usable probe area (m^2)
    #I = current # Ion saturation current (A)
    #Te = temperature_array # Electron temperature (eV)
    #mi = m_i # mass of ion (kg)
    
    for i in range(len(current)):
        # If temperature is <= 0, use 0.001 instead to avoid math errors
        safe_temp = max(temperature[i], 0.001)
        
        n = 7.2*10**20 * ( current[i] / np.sqrt(safe_temp) ) # hand calculated density using the ion saturation current formula with a pre-factor of 7.2*10^20 to get the correct order of magnitude for the density
        #n = (2 * current[i])/ (e * A * (np.sqrt(safe_temp * e/m_i))) # hand calculated density using the ion saturation current formula
        safe_n = max(0,n) # provents negative density calculation
        density.append(safe_n)

    density_array = np.array(density)
    return density_array
#=============================================================================================#
# Single shot Plotter
def single_shot_plotter(shot_number, Rj1, distance ):
    _, _ ,Ch2_signal_raw, time_array, Ch3_signal_raw, Ch4_signal_raw = Triple_Probe_data_pull(shot_number)
    current, temperature, V_float = outputs(Ch2_signal_raw, Ch3_signal_raw, Ch4_signal_raw, Rj1)
    density = Density_calculation(current, temperature)
    plt.figure(figsize=(16, 12))

    plt.subplot(3,2,1)
    plt.suptitle(f"{shot_number} ~{distance} cm from axis ", fontsize=16, fontweight='bold')

    plt.plot(time_array, current)
    plt.title('Ion Saturation Current')
    #plt.xlim(0,16)
    plt.ylabel('Current (A)')
    plt.xlabel('Time (ms)')

    plt.subplot(3,2,2)
    plt.title('Temperature from power supply')
    plt.plot(time_array, temperature)
    #plt.xlim(0,16)
    plt.ylabel('Voltage (eV)')
    plt.xlabel('Time (ms)')

    plt.subplot(3,2,3)
    plt.plot(time_array, V_float)
    plt.title('Floating Voltage')
    #plt.xlim(0,16)
    plt.ylabel('Voltage (V)')
    plt.xlabel('Time (ms)')

    plt.subplot(3,2,4)

    plt.plot(time_array, density)
    plt.ylabel('Density (m^-3)')
    #plt.xlim(0,16)
    plt.ylim(0, 5e19)
    plt.xlabel('Time (ms)')
    plt.title('Density hand calculated')

    plt.tight_layout()

    plt.show()
#====================================================================================#  
# Big Function #
def avrg_Triple_Probe_data_pull(date, data_array, Rj1):
    
    # Creating the MDSplus shot numbers based on date and shot index
    #shot_start = int(f'{str(date).strip()}{str(start_num).zfill(3)}')
    #shot_end = int(f'{str(date).strip()}{str(end_num).zfill(3)}')

    # This dictionary will hold all our finished, averaged data groups
    averaged_results = {}
    #repeat = shot_end - shot_start + 1
    repeat = len(data_array)
    print(f"length of repeat {repeat}")
    total_Ch2 = None
    total_Ch3 = None
    total_Ch4 = None
    time_vector = None
    density = None

    for i in range(len(data_array)):
        print(f"i:{i} shot number = {data_array[i]}")
        shot = int(f'{str(date).strip()}{str(data_array[i]).zfill(3)}')
        print(f" shot {shot}")
        #print(f"shot number: {current_shot}")
        # Initialize placeholders for our running sums
            # Open the tree for the current shot
        tree = mds.Tree("wham", shot)
            
        Ch_02 = "raw.TRIPRO_SCOPE.CH_02.SIGNAL" # current
        Ch_03 = "raw.TRIPRO_SCOPE.CH_03.SIGNAL" # Temperature
        Ch_04 = "raw.TRIPRO_SCOPE.CH_04.SIGNAL" # Floating Voltage

            # Grab the raw data
        ch2_data = tree.getNode(Ch_02).getData().data()
        ch3_data = tree.getNode(Ch_03).getData().data()
        ch4_data = tree.getNode(Ch_04).getData().data() 
            
            # Initialize arrays on the first shot of the repeat block
        if total_Ch2 is None:
            total_Ch2 = np.zeros_like(ch2_data, dtype=np.float64)
            total_Ch3 = np.zeros_like(ch3_data, dtype=np.float64)
            total_Ch4 = np.zeros_like(ch4_data, dtype=np.float64)
            time_vector = tree.getNode(Ch_02).dim_of().data() * 1000 # convert to ms

            # Add this shot's data to the running totals
        total_Ch2 += ch2_data
        total_Ch3 += ch3_data
        total_Ch4 += ch4_data
            
    fixed_time_array = []
    for i in range(len(time_vector)):
        fixed_time_array.append((time_vector[i]) - 5)

    fixed_time_array = np.array(fixed_time_array) # convert to ms

    # Divide the accumulated sum by the repeat factor to get the clean average
    avg_Ch2 = total_Ch2 / repeat
    avg_Ch3 = total_Ch3 / repeat
    avg_Ch4 = total_Ch4 / repeat

    Rj1 = Rj1 # Ohm Variable Resistor
    R1 = 100000 # Ohm
    R2 = 5000 # Ohm
        
    current = ( avg_Ch2/Rj1) # units (A)
    
    ## Floating Voltage ##

    V_float = ( avg_Ch4 * 51 ) # Voltage across 50 Ohm resistor
        
    volt_divider =  (R1 + R2) / R2 # voltage divider ratio for 100k + 5k/ 5k resistor
    temperature = (( avg_Ch3 * volt_divider))/ np.log(2) # convert from eV to V

    density_array = Density_calculation(current, temperature)
    
    averaged_results= {
        "current": current,
        "temperature": temperature,
        "V_float": V_float,
        "time": fixed_time_array,
        "density": density_array
    }
    return averaged_results
#====================================================================================#
def avrg_shot_plotter(averaged_data, distance):
    plt.figure(figsize=(16, 12))
    plt.subplot(3,2,1)
    plt.suptitle(f"Shots ~{distance} cm from axis ", fontsize=16, fontweight='bold')
    plt.plot(averaged_data["time"],averaged_data["current"])
    plt.title('Ion Saturation Current')
    plt.xlim(0,16)
    plt.ylabel('Current (A)')
    plt.xlabel('Time (ms)')
    plt.subplot(3,2,2)
    plt.title('Temperature from power supply')
    plt.plot(averaged_data["time"],averaged_data["temperature"])
    plt.xlim(0,16)
    plt.ylabel('Voltage (eV)')
    plt.xlabel('Time (ms)')
    plt.subplot(3,2,3)
    plt.plot(averaged_data["time"],averaged_data["V_float"])
    plt.title('Floating Voltage')
    plt.xlim(0,16)
    plt.ylabel('Voltage (V)')
    plt.xlabel('Time (ms)')
    plt.subplot(3,2,4)
    plt.plot(averaged_data["time"],averaged_data["density"])
    plt.ylabel('Density (m^-3)')
    plt.xlim(0,16)
    plt.ylim(0, 7e19)
    plt.xlabel('Time (ms)')
    plt.title('Density hand calculated')
    plt.tight_layout()
    plt.show()

#====================================================================================#
def h5file_format(data_signals, directory_path, filename):
    # Define your directory path
    # Define your filename 
    
    # Create the directory
    os.makedirs(directory_path, exist_ok=True)

    print(f"Directory '{directory_path}' is ready!")

    full_filepath = os.path.join(directory_path, filename)

    with h5py.File(full_filepath, "w") as hf:
        for key, value in data_signals.items():
            # create_dataset saves the array
            # compression="gzip" makes the file significantly smaller
            hf.create_dataset(key, data=value, compression="gzip", compression_opts=4)

    print(f"Successfully saved to {full_filepath}")
    
#====================================================================================#

def organize_folder(directory_path):

    # 1. Get all H5 files in the directory
    files = [f for f in os.listdir(directory_path) if f.endswith(".h5")]


    # 2. Define a sorting function to extract the numbers
    def extract_probe_coordinates(filename):
        # This regex looks for 'R_', followed by digits, an underscore, and more digits
        match = re.search(r"radius_(\d+)_", filename)
        if match:
            cm = int(match.group(1))  # First ## (e.g., 16)
            return (cm)  # Returns a tuple like (16, 5)
        return (0, 0)  # Fallback for files that don't match the pattern


    # 3. Sort the files using the numeric tuple as the key
    sorted_files = sorted(files, key=extract_probe_coordinates)
    return sorted_files
#====================================================================================#
# NEEDED CODE, Interperlation Code #
def find_bounding_points(x, x_array):
    # Find the index where x would fit
    idx = np.searchsorted(x_array, x)
    
    # Handle the lower edge case (e.g., x = 0.0)
    if idx == 0:
        return 0, 1
    # Handle the upper edge case
    if idx >= len(x_array):
        return len(x_array) - 2, len(x_array) - 1
        
    # Standard case: idx is the higher point, idx-1 is the lower point
    return idx - 1, idx
#====================================================================================#
def mid_plane_location_finder(exp_shaft_location):
    
    exp_midplane_location = [] # actual midplane location
    # calculated with Levis Code #
    exposed_shaft_location = np.array([2.6416, 3.2516, 3.8636, 4.4756, 5.0896, 5.7056, 6.3246, 6.9466, 7.5726, 8.2026, 8.8376, 9.4786, 10.1266, 10.7806, 11.4426, 12.1126, 12.5016, 12.7916, 13.4816, 14.1816, 14.8936, 15.6176, 16.3556, 17.1086, 17.8776, 18.6636, 19.4686, 20.2936, 21.1406, 22.0126]) # calculated with Levis Code
    midplane_location = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15.570, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]) 

    for i in range(len(exp_shaft_location)):
        target_x = exp_shaft_location[i]
        #print(f"target_x = {target_x} ")
        idx_low, idx_high = find_bounding_points(target_x, exposed_shaft_location)
        
        if exp_shaft_location[i] == 0.0:
            exp_midplane_location.append(0)
        else:

            x1 = exposed_shaft_location[idx_low]
            x2 = exposed_shaft_location[idx_high]
            y1 = midplane_location[idx_low]
            y2 = midplane_location[idx_high]

            y = ((y2 - y1) / (x2 - x1)) * (target_x - x1) + y1
            
            exp_midplane_location.append(y)

    exp_midplane_location = np.array(exp_midplane_location) 
    exp_midplane_location = np.round(exp_midplane_location, 2) 
    
    return exp_midplane_location

#====================================================================================#
def file_for_radius(radius, sorted_files):
    # Pick the file whose name carries this radius, instead of trusting position.
    # sorted_files is sorted by radius ascending (0 -> 18), but a location list built
    # from a dict's keys runs in insertion order (18 -> 0), so pairing them by index
    # hands every location the wrong file and silently reverses the radius labels.
    for filename in sorted_files:
        match = re.search(r"radius_(\d+)_", filename)
        if match and int(match.group(1)) == int(round(radius)):
            return filename
    raise KeyError(f"no file for radius {radius} in {sorted_files}")
#====================================================================================#
def data_avg_puller(signal, exp_midplane_location,time_points, dictionary_of_files, sorted_files):
    # time_points need to be a np.array of time points in ms that you want to average over.
    data_at_midplane = {}
    for locations in exp_midplane_location:
        data_at_midplane[locations] = None
    
    dt = (time_points[1] - time_points[0])/2

    time_avrg_dic = {}
    for location in exp_midplane_location:
        time_avrg_dic[location] = 0.0
        
    for i in range(len(list(data_at_midplane.keys()))):
        
        location = list(data_at_midplane.keys())[i]
        avg_time_points = []
        avg_data_points = []
        
        # Look the file up by this location's radius. Was sorted_files[i], which assumed
        # exp_midplane_location and sorted_files were in the same order. In 260726 they
        # were opposite (keys 18->0, files 0->18), so key 14 read radius_4, key 2 read
        # radius_16, and every radius label in the returned dict came out reversed.
        file_source = f"{dictionary_of_files}{file_for_radius(location, sorted_files)}"
        with h5py.File(file_source, "r") as hf:
            # Read a specific array back into a numpy array
            #current_data = hf["current"][:]
            time_data = hf["time"][:]
            data = hf[f"{signal}"][:]
            # Find the index of the value closest to 0.0
        cutoff_index = np.abs(time_data - 0.0).argmin()
            # 2. Slice the arrays from that index forward
        time = time_data[cutoff_index:]
        data= data[cutoff_index:]
            
            # Find the index of the value closest to 0.0
        cutoff_index = np.abs(time_data - 0.0).argmin()

            # Slice the arrays from that index forward

        for i in range(len(time_points)):
            time_point = time_points[i]
            
                
                # Find the index of the value closest to the current time point
            index = np.abs(time - time_point).argmin()
                #print(f"Time point: {time_point} ms, Index: {index}, Time at index: {time[index]} ms, Density at index: {density[index]} cm^-3")

                # --- FIXED LOGIC HERE ---
            target_neg = time[index] - dt
            neg_dt_index = np.abs(time - target_neg).argmin() # Subtracted from the whole 'time' array
            target_pos = time[index] + dt
            pos_dt_index = np.abs(time - target_pos).argmin() # Subtracted from the whole 'time' array   
                
            time_value = np.sum(time[neg_dt_index:pos_dt_index]) / (pos_dt_index - neg_dt_index)
            data_value = np.sum(data[neg_dt_index:pos_dt_index]) / (pos_dt_index - neg_dt_index)
            avg_time_points.append(time_value)
            avg_data_points.append(data_value)
            #print(len(avg_data_points))
        data_at_midplane[location] = avg_data_points
        time_avrg_dic[location] = avg_time_points
        
    return data_at_midplane, time_avrg_dic
#====================================================================================#
def data_vs_radius(data, time_points):
    
    data_at_time = {}
    for time in time_points:
        data_at_time[time] = None

    for i in range(len(list(data_at_time.keys()))):
        time_radius = []
        for location in range(len(list(data.keys()))):
            location = list(data.keys())[location]
            
            data_value = data[location][i]
            time_radius.append(data_value)
        data_at_time[time_points[i]] = time_radius

    radius = list(data.keys())
    radius = np.array(radius)

    return data_at_time, radius
#====================================================================================#
def plot_data_vs_radius(data, ax, radius,t1,t2, correction_factor=1):
    if not correction_factor: 
        correction_factor = 1

    key_list = list(data.keys())

    # 2. Slice the list from index 2 to 10 (remembers Python stops right before index 10)
    sliced_keys = key_list[t1:t2]
    
    # 3. Loop through only those sliced keys
    for time_point in sliced_keys:   
        # Extract the arrays for this specific time point window
        window_times = np.array(data[time_point]) * correction_factor
        
        # Plot this specific window group
        ax.plot(radius, window_times, marker='o', label=f' {time_point} ms')
        #ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
#====================================================================================#

def plasma_potential_function(exp_midplane_location, time_points,dictionary, sorted_files):
    m_p = 1.67262e-27 # kg
    m_e = 9.10938e-31 # kg
    m_i = 2 * m_p # mass of D2
    mu = np.log(np.sqrt( (m_i) / (2* np.pi * m_e))) 

    
    dt = (time_points[1] - time_points[0])/2
    
    plasma_potential_at_midplane = {}
    for locations in exp_midplane_location:
        plasma_potential_at_midplane[locations] = None
        
    time_avrg_dic = {}
    for location in exp_midplane_location:
        time_avrg_dic[location] = 0.0
    
    for i in range(len(list(plasma_potential_at_midplane.keys()))):
            
        location = list(plasma_potential_at_midplane.keys())[i]
        avg_time_points = []
        avg_plasma_potential_points = []
            
        # Same lookup-by-radius as data_avg_puller. Was sorted_files[i], so this function
        # carried the identical reversal: the plasma potential returned for one radius
        # actually belonged to another. Because ExB_function differentiates this dict with
        # respect to radius, the reversal also flipped the sign of every drift velocity.
        file_source = f"{dictionary}{file_for_radius(location, sorted_files)}"

        with h5py.File(file_source, "r") as hf:
                # Read a specific array back into a numpy array
            time_data = hf["time"][:]
            V_float = hf["V_float"][:]
            temperture = hf["temperature"][:]
                # Find the index of the value closest to 0.0
            cutoff_index = np.abs(time_data - 0.0).argmin()
                
                # 2. Slice the arrays from that index forward
            time = time_data[cutoff_index:]
            V_float= V_float[cutoff_index:]
            temperture = temperture[cutoff_index:]
                
                # Slice the arrays from that index forward

        for i in range(len(time_points)):
            time_point = time_points[i]
            
                    # Find the index of the value closest to the current time point
            index = np.abs(time - time_point).argmin()
                
            target_neg = time[index] - dt
            neg_dt_index = np.abs(time - target_neg).argmin() # Subtracted from the whole 'time' array
            
            target_pos = time[index] + dt
            pos_dt_index = np.abs(time - target_pos).argmin() # Subtracted from the whole 'time' array
        
                    
            time_value = np.sum(time[neg_dt_index:pos_dt_index]) / (pos_dt_index - neg_dt_index)
            V_float_value = np.sum(V_float[neg_dt_index:pos_dt_index]) / (pos_dt_index - neg_dt_index)
            temperture_value =np.sum(temperture[neg_dt_index:pos_dt_index]) / (pos_dt_index - neg_dt_index)
            plamsma_potential_value = V_float_value + mu* temperture_value
            avg_time_points.append(time_value)
            avg_plasma_potential_points.append(plamsma_potential_value)
            
        plasma_potential_at_midplane[location] = avg_plasma_potential_points
        time_avrg_dic[location] = avg_time_points
            
    return plasma_potential_at_midplane, time_avrg_dic
#====================================================================================#
def signal_shift_function_V2(ref_shot_number ,shot_number):
    # Choose a threshold halfway up the rising edge (e.g., 2.0 Volts)
    threshold = 2.0
    data_trigger_array, _, raw_current, _ , raw_temperture, raw_floating_voltage = Triple_Probe_data_pull(shot_number)
    correct_trigger , _ ,_ , _ , _, _ = Triple_Probe_data_pull(ref_shot_number)
    # np.argmax returns the index of the FIRST element that is True (above the threshold)
    closet_index = np.argmax(data_trigger_array > threshold)
    closet_reference_index = np.argmax(correct_trigger > threshold)

    # Calculate the true delta
    delta_index = closet_reference_index - closet_index
    #print(f"True trigger index 70: {closet_index}")
    #print(f"True trigger index 108: {closet_reference_index}")
    #print(f"Shifting Trig 70 to the right by {delta_index} indices.")

    # Now run the roll shift
    # what it is doing is the delta_index are rolled over so the delta index amount the end of the array are moved to the front of the array
    fixed_current = np.roll(raw_current, delta_index)
    fixed_temp = np.roll(raw_temperture, delta_index)
    fixed_floating_voltage = np.roll(raw_floating_voltage, delta_index)
    
    fixed_current[:delta_index] = 0 # this then makes the rolled over delta_index values equal to zero
    fixed_temp[:delta_index] = 0
    fixed_floating_voltage[:delta_index] = 0
    
    return fixed_current, fixed_temp, fixed_floating_voltage

#====================================================================================#

def Avrg_tri_probe_data_puller_with_error_correction(date, ref_shot_number, start_num, end_num, Rj1):
    
# Convert your range to a list so we can easily grab the first one
    shot_start = int(f'{str(date).strip()}{str(start_num).zfill(3)}')
    shot_end = int(f'{str(date).strip()}{str(end_num).zfill(3)}')

    shots = list(range(shot_start, shot_end + 1))

    # 1. Process the very first shot to establish our starting 50k array
    first_shot = shots[0]
    print(f"Processing starting shot number: {first_shot}")
    current_array, temp, floating_volt = signal_shift_function_V2(ref_shot_number, first_shot)

    # Make sure it's a NumPy array so '+' does math instead of joining
    current_array = np.array(current_array)

    # 2. Loop through the REST of the shots and add them to the starting array
    for i in shots[1:]:
        print(f"Processing shot number: {i}")
        fixed_current, fixed_temp, fixedfloating_volt = signal_shift_function_V2(ref_shot_number, i)
        
        # Add the signals element-by-element
        current_array = current_array + np.array(fixed_current)
        temp = temp + np.array(fixed_temp)
        floating_volt = floating_volt + np.array(fixedfloating_volt)

    avg_current_array = current_array / len(shots)
    avg_temp = temp / len(shots)
    avg_floating_volt = floating_volt / len(shots)

    Rj1 = Rj1 # Ohm Variable Resistor
    R1 = 100000 # Ohm
    R2 = 5000 # Ohm
                
    current = ( avg_current_array/Rj1) # units (A)
            
    V_float = ( avg_floating_volt * 51 ) # Voltage across 50 Ohm resistor
                
    volt_divider =  (R1 + R2) / R2 # voltage divider ratio for 100k + 5k/ 5k resistor
    temperature = (( avg_temp * volt_divider))/ np.log(2) # convert from eV to V

    density_array = Density_calculation(current, temperature)
    
    #grabing a time vector from MDSplus to use as the time base for the averaged results
    Ch_02 = "raw.TRIPRO_SCOPE.CH_02.SIGNAL" # current
    tree = mds.Tree("wham", shot_start)
    time_vector = tree.getNode(Ch_02).dim_of().data() * 1000 # convert to ms
    fixed_time_array = []
    for i in range(len(time_vector)):
        fixed_time_array.append((time_vector[i]) - 5)
    fixed_time_array = np.array(fixed_time_array) # convert to ms
    
    averaged_results= {
            "current": current,
            "temperature": temperature,
            "V_float": V_float,
            "time": fixed_time_array,
            "density": density_array
        }
    return averaged_results

#====================================================================================#

def ExB_function(radius, pp_vs_time):
    selected_radius = radius # units in cm
    time_points = list(pp_vs_time.keys())

    ExB_at_midplane = {}
    for time in time_points:
        ExB_at_midplane[time] = None
        
    for i in range(len(time_points)):
        print(f"time point = {time_points[i]} ms")
        selected_pp = pp_vs_time[time_points[i]] # in voltages
        centered_radius = []
        velocity_array = []
        B_field = 0.42725 # Tesla # assumption constant B field

        for ii in range(len(selected_radius) - 1):
            # 1. Calculate E-field (Converting cm to meters in denominator -> V/m)
            delta_r_meters = (selected_radius[ii+1] - selected_radius[ii]) * 1e-2
            E_field = - (selected_pp[ii+1] - selected_pp[ii]) / delta_r_meters # Volts/meter
            
            # 2. Calculate centered radius in cm (for plotting)
            centered_rad = (selected_radius[ii+1] + selected_radius[ii]) / 2
            centered_radius.append(centered_rad)
            
            # 3. Calculate linear drift velocity (V/m / Tesla -> m/s)
            velocity = E_field / B_field
            velocity_array.append(velocity) 
            
            # 4. Calculate angular velocity (m/s / meters -> rad/s)
            centered_rad_meters = centered_rad * 1e-2
        
        ExB_at_midplane[time_points[i]] = velocity_array
        
    return ExB_at_midplane , centered_radius

#====================================================================================#
def grab_calculate_Triple_probe_data(directory_path, exp_shaft_location):
    sorted_files = organize_folder(directory_path)
    print(f"length of sorted_files {len(sorted_files)}")

    time_points = np.arange(2,10.5,1)
    
    exp_midplane_location = mid_plane_location_finder(exp_shaft_location)
    print(f"length of exp_midplane list: {len(exp_midplane_location)}")
    print(f"Midplane locations are: {exp_midplane_location}")
    avg_density,_ = data_avg_puller("density",exp_midplane_location,time_points,directory_path,sorted_files)
    avg_V_f ,_ = data_avg_puller("V_float",exp_midplane_location,time_points,directory_path,sorted_files)
    avg_temp, _ = data_avg_puller("temperature", exp_midplane_location,time_points,directory_path,sorted_files)
    plasma_potential, _ = plasma_potential_function( exp_midplane_location,time_points,directory_path,sorted_files)

    density_vs_time, radius = data_vs_radius(avg_density,time_points)
    V_float_vs_time ,_ = data_vs_radius(avg_V_f,time_points)
    temp_vs_time, _ =data_vs_radius(avg_temp,time_points)
    pp_vs_time , _ = data_vs_radius(plasma_potential,time_points)
    
    return density_vs_time , V_float_vs_time, temp_vs_time, pp_vs_time, radius
#====================================================================================#
# Use this if you used 3D printed Spacers...
def grab_calculate_Triple_probe_data_V2(directory_path, exp_midplane_location):
    sorted_files = organize_folder(directory_path)
    print(f"length of sorted_files {len(sorted_files)}")

    time_points = np.arange(1,10.5,1)
    
    print(f"length of exp_midplane list: {len(exp_midplane_location)}")
    print(f"Midplane locations are: {exp_midplane_location}")
    avg_density,_ = data_avg_puller("density",exp_midplane_location,time_points,directory_path,sorted_files)
    avg_V_f ,_ = data_avg_puller("V_float",exp_midplane_location,time_points,directory_path,sorted_files)
    avg_temp, _ = data_avg_puller("temperature", exp_midplane_location,time_points,directory_path,sorted_files)
    plasma_potential, _ = plasma_potential_function( exp_midplane_location,time_points,directory_path,sorted_files)

    density_vs_time, radius = data_vs_radius(avg_density,time_points)
    V_float_vs_time ,_ = data_vs_radius(avg_V_f,time_points)
    temp_vs_time, _ =data_vs_radius(avg_temp,time_points)
    pp_vs_time , _ = data_vs_radius(plasma_potential,time_points)
    
    return density_vs_time , V_float_vs_time, temp_vs_time, pp_vs_time, radius
#====================================================================================#
print("Triple_probe_library is installed")

