## Quantity Analysis

# Area of proportions calculation
def calculate_area_proportions(binary_masks_train):
    proportions = []
    for mask in binary_masks_train:
        total_pixels = mask.size
        forested_pixels = np.sum(mask == 0)
        deforested_pixels = np.sum(mask == 1)

        # Calculate proportions
        forested_proportion = forested_pixels / total_pixels
        deforested_proportion = deforested_pixels / total_pixels

        proportions.append((deforested_proportion, forested_proportion))

    return proportions

# Example usage
proportions = calculate_area_proportions(binary_masks_train)
for i, (deforested, forested) in enumerate(proportions):
    print(f"Image {i}: Forested Area = {forested*100:.2f}%, Deforested Area = {deforested*100:.2f}%")

# Summarizing Statistical Analysis
def summarize_statistics(proportions):

    deforested_areas = [p[0] for p in proportions]
    forested_areas = [p[1] for p in proportions]

    stats = {
        'average_deforested': np.mean(deforested_areas),
        'max_deforested': np.max(deforested_areas),
        'min_deforested': np.min(deforested_areas),
        'average_forested': np.mean(forested_areas),
        'max_forested': np.max(forested_areas),
        'min_forested': np.min(forested_areas),
    }

    return stats

# Example usage
stats = summarize_statistics(proportions)
print("Deforestation Statistics:")
for key, value in stats.items():
    print(f"{key}: {value*100:.2f}%")

# Box Plot of Statistical data
def plot_boxplot(proportions):
    deforested_areas = [p[0] for p in proportions]
    forested_areas = [p[1] for p in proportions]

    # Prepare data for plotting
    data = {
        'Deforested': deforested_areas,
        'Forested': forested_areas
    }

    # Create a dataframe for seaborn plotting
    sns.set(style="whitegrid")
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=[data['Deforested'], data['Forested']])
    plt.xticks([0, 1], ['Deforested', 'Forested'])
    plt.title('Box Plot of Deforested and Forested Area Proportions')
    plt.ylabel('Proportion')
    plt.show()

# Example usage
plot_boxplot(proportions)

## Evaluating Binary Masks and its Proportions visually

def display_binary_masks_with_proportions(binary_masks_train, proportions, num_images=5):
    fig, axes = plt.subplots(num_images, 2, figsize=(10, num_images * 5))

    for i in range(num_images):
        # Binary mask
        ax = axes[i, 0]
        ax.imshow(binary_masks_train[i], cmap='gray')
        ax.set_title(f'Binary Mask Train{i}')
        ax.axis('off')

        # Proportion info
        ax = axes[i, 1]
        deforested_proportion = proportions[i][0] * 100
        forested_proportion = proportions[i][1] * 100
        ax.text(0.5, 0.5,
                f'Deforested: {deforested_proportion:.2f}%\nForested: {forested_proportion:.2f}%',
                fontsize=12, ha='center', va='center')
        ax.set_title(f'Proportions {i}')
        ax.axis('off')

    plt.tight_layout()
    plt.show()

# Example usage
# Assuming 'binary_masks' contains the binary masks and 'proportions' contains the proportions
display_binary_masks_with_proportions(binary_masks_train, proportions, num_images=30)
