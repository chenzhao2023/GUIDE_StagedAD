function convert_interfile_to_nifti(header_filename, data_filename, output_nii_filename)
    % Convert Interfile .hdr and .i files and save the 3D image as a NIfTI file.

    % Initialize variables for the header data

    addpath(genpath("nifti_matlab_tool"))
    bytes_per_pixel = 4;  % 4 bytes per pixel (float32)
    dtype = 'float32';  % Data type corresponding to 4 bytes per pixel (little-endian)

    % Open and read the header file
    fid = fopen(header_filename, 'r');
    if fid == -1
        error('Failed to open header file: %s', header_filename);
    end

    % Initialize matrix size variable
    matrix_size = [0, 0, 0]; 

    % Read the header file to extract matrix size information
    while true
        line = fgetl(fid);
        if contains(line, 'matrix size [1]')
            % Extract matrix size value for [1]
            temp = textscan(line, '%s');
            matrix_size(1) = str2double(temp{1}{end});
        elseif contains(line, 'matrix size [2]')
            % Extract matrix size value for [2]
            temp = textscan(line, '%s');
            matrix_size(2) = str2double(temp{1}{end});
        elseif contains(line, 'matrix size [3]')
            % Extract matrix size value for [3]
            temp = textscan(line, '%s');
            matrix_size(3) = str2double(temp{1}{end});
            break;  % All matrix size values are extracted
        end
    end
    fclose(fid);  % Close the header file

    % Ensure the matrix size is correct
    if any(matrix_size == 0)
        error('Matrix size could not be parsed correctly from the header file.');
    end

    % Open the raw data file
    fid = fopen(data_filename, 'r');
    if fid == -1
        error('Failed to open data file: %s', data_filename);
    end

    % Move to the beginning of the data (in case there is a header before the data)
    fseek(fid, 0, 'bof');  % Ensure we are at the start of the binary data

    % Read the raw data (image)
    image_data = fread(fid, prod(matrix_size), dtype);
    fclose(fid);  % Close the data file

    % Check if the data was read correctly
    if length(image_data) ~= prod(matrix_size)
        error('Error reading data: Expected %d values, but got %d', prod(matrix_size), length(image_data));
    end

    % Reshape the image data to match the matrix size
    image = reshape(image_data, matrix_size);

    % Create the NIfTI structure using custom header and image
    nii = make_nii(image);  % This will create a NIfTI image structure

    % Set affine matrix (identity matrix as default)
    nii.hdr.hist.sform_code = 1;
    nii.hdr.hist.srow_x = [1 0 0 0];
    nii.hdr.hist.srow_y = [0 1 0 0];
    nii.hdr.hist.srow_z = [0 0 1 0];
    
    % Save the NIfTI image to disk
    save_nii(nii, output_nii_filename);
end
