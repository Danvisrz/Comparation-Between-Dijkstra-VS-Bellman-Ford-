import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def get_standard_image():
    """
    Mengambil citra standar 'cameraman' langsung dari library skimage.
    Citra ini otomatis berformat grayscale 2D array.
    """
    # Memuat gambar cameraman bawaan
    img = data.camera() 
    return img

def add_gaussian_noise(image, mean=0, std=25):
    """
    Menambahkan Gaussian noise pada citra untuk menguji ketangguhan algoritma pencarian jalur.
    """
    # Membuat matriks noise dengan distribusi normal
    gauss_noise = np.random.normal(mean, std, image.shape)
    
    # Menambahkan noise ke citra asli dan membatasi nilai agar tetap di rentang piksel 0-255
    noisy_image = image + gauss_noise
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    
    return noisy_image

def show_images(original, noisy):
    """
    Menampilkan perbandingan citra asli dan citra ber-noise.
    """
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(original, cmap='gray')
    plt.title("Citra Asli (Cameraman)")
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(noisy, cmap='gray')
    plt.title(f"Citra dengan Gaussian Noise")
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def build_image_graph(image, penalty_theta=200):
    """
    Mengonversi citra 2D menjadi graf Adjacency List dengan 4-Connectivity.
    Termasuk perhitungan bobot edge yang memungkinkan nilai negatif.
    """
    rows, cols = image.shape
    graph = {}
    
    # Pre-compute integer image untuk menghindari overflow pada uint8
    img_int = image.astype(np.int32)
    
    # Pergerakan 4-Connectivity: (Atas, Bawah, Kiri, Kanan)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    
    for r in range(rows):
        for c in range(cols):
            current_node = (r, c)
            graph[current_node] = []
            
            # Cek tetangga
            for dr, dc in directions:
                nr, nc = r + dr, c + dc
                
                # Pastikan tetangga masih berada di dalam batas gambar
                if 0 <= nr < rows and 0 <= nc < cols:
                    neighbor_node = (nr, nc)
                    
                    # Hitung selisih intensitas mutlak
                    intensity_diff = abs(img_int[r, c] - img_int[nr, nc])
                    
                    # Formulasi bobot: Semakin kontras, semakin kecil bobotnya.
                    # Dikurangi penalty_theta untuk memunculkan bobot negatif.
                    weight = 255 - intensity_diff - penalty_theta
                    
                    graph[current_node].append((neighbor_node, weight))
                    
    return graph

# --- BLOK EKSEKUSI ---
if __name__ == "__main__":
    try:
        # 1. Ambil Citra Standar & Tambahkan Noise
        img_original = get_standard_image()
        img_noisy = add_gaussian_noise(img_original, std=30)
        
        # 2. Tampilkan Hasilnya
        show_images(img_original, img_noisy)
        
        print(f"Dimensi citra: {img_original.shape} piksel.")
        
        # KONVERSI GRAF
        print("\nMemulai proses pemodelan graf...")
        
        # Kita gunakan citra yang ber-noise untuk pengujian
        image_graph = build_image_graph(img_noisy, penalty_theta=200)
        
        # Validasi hasil konversi
        total_nodes = len(image_graph)
        sample_node = (128, 128) # Ambil sampel titik di tengah gambar
        sample_edges = image_graph[sample_node]
        
        print(f"Pemodelan graf selesai!")
        print(f"Total Simpul (Nodes)  : {total_nodes} piksel.")
        print(f"Contoh Edge dari titik {sample_node} (Format: ((baris, kolom), bobot)):")
        for edge in sample_edges:
            print(f"  -> {edge}")
            
    except Exception as e:
        print(f"Error: {e}")