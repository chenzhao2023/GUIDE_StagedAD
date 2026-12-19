function avg_pet = coregister_and_average_pet(pet_images, output_filename)
    % This function performs:
    % 1. Co-registration of dynamic PET frames to the first frame.
    % 2. Averaging of all co-registered frames (including the first frame).
    % 3. Saving the averaged image with the specified filename.
    %
    % Inputs:
    %   - pet_images: A cell array of full paths to the PET image files.
    %   - output_filename: The filename for the averaged PET image (e.g., 'averaged_pet.nii').
    %
    % Outputs:
    %   - avg_pet: Full path to the saved averaged PET image.
    %
    % Example usage:
    %   pet_images = {'frame1.nii', 'frame2.nii', 'frame3.nii'};
    %   avg_pet = coregister_and_average_pet(pet_images, 'averaged_pet.nii');

    % Check if SPM is installed
    
    addpath(genpath("spm12"))

    if isempty(which('spm'))
        error('SPM is not found. Please add SPM to your MATLAB path.');
    end

    spm('defaults', 'PET');
    spm_jobman('initcfg');

    % Reference image (first frame)
    ref_image = pet_images{1};
    coregistered_images = {ref_image}; % Store registered images (including the first frame)

    % Loop through each PET image (excluding the first, which is the reference)
    for i = 2:length(pet_images)
        source_image = pet_images{i};

        % Define SPM coregistration batch
        matlabbatch = {};
        matlabbatch{1}.spm.spatial.coreg.estwrite.ref = {ref_image};  % Reference frame
        matlabbatch{1}.spm.spatial.coreg.estwrite.source = {source_image};  % Moving image
        matlabbatch{1}.spm.spatial.coreg.estwrite.other = {''};  % No other images
        matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.cost_fun = 'nmi'; % Normalized mutual information
        matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.sep = [4 2]; % Separation
        matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.tol = [0.02 0.02 0.02 0.001 0.001 0.001 0.01 0.01 0.01 0.001 0.001 0.001]; % Tolerance
        matlabbatch{1}.spm.spatial.coreg.estwrite.eoptions.fwhm = [7 7]; % Smoothing
        matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.interp = 4; % Interpolation
        matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.wrap = [0 0 0]; % No wrapping
        matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.mask = 0; % No masking
        matlabbatch{1}.spm.spatial.coreg.estwrite.roptions.prefix = 'r'; % Prefix for registered images

        % Run the SPM job
        spm_jobman('run', matlabbatch);
        
        % Store the newly registered image
        [path, name, ext] = fileparts(source_image);
        registered_image = fullfile(path, ['r', name, ext]); 
        coregistered_images{end+1} = registered_image; % Add to list

        fprintf('Co-registered %s to %s\n', source_image, ref_image);
    end

    % ===========================
    %  AVERAGING CO-REGISTERED FRAMES
    % ===========================
    fprintf('Averaging co-registered frames...\n');

    % Define the batch for image calculation
    matlabbatch = {};
    matlabbatch{1}.spm.util.imcalc.input = coregistered_images'; % Transpose for compatibility
    [output_folder, output_name, ext] = fileparts(output_filename);
    matlabbatch{1}.spm.util.imcalc.output = [output_name, ext];  % Just the filename
    matlabbatch{1}.spm.util.imcalc.outdir = {output_folder};  % Ensure correct output directory
    matlabbatch{1}.spm.util.imcalc.expression = 'mean(X)'; % Compute the mean of the images
    matlabbatch{1}.spm.util.imcalc.var = struct('name', {}, 'value', {});
    matlabbatch{1}.spm.util.imcalc.options.dmtx = 1; % Treat images as matrix
    matlabbatch{1}.spm.util.imcalc.options.mask = 0; % No masking
    matlabbatch{1}.spm.util.imcalc.options.interp = 4; % Interpolation
    matlabbatch{1}.spm.util.imcalc.options.dtype = 16; % Save as 16-bit float

    % Run the averaging job
    spm_jobman('run', matlabbatch);

    % Ensure the full path to the saved file
    avg_pet = fullfile(fileparts(ref_image), output_filename);
    fprintf('Averaged PET image saved as: %s\n', avg_pet);

    disp('Processing completed successfully.');
end
