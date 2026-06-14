import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import data
import heapq
import time
import tracemalloc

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

def dijkstra_segmentation(graph, source, target):
    """
    Mencari rute terpendek dari source ke target menggunakan algoritma Dijkstra.
    Dilengkapi dengan perekaman waktu eksekusi dan penggunaan memori.
    """
    print(f"\n[Dijkstra] Memulai pencarian rute dari {source} ke {target}...")
    
    # Memulai perekaman metrik performa
    tracemalloc.start()
    start_time = time.perf_counter()
    
    min_heap = [(0, source)]
    cost_dict = {source: 0}
    parent = {}
    visited = set()
    
    while min_heap:
        curr_cost, curr_node = heapq.heappop(min_heap)
        
        # Jika sudah mencapai target, hentikan eksplorasi
        if curr_node == target:
            break
            
        if curr_node in visited:
            continue
            
        visited.add(curr_node)
        
        # Cek semua tetangga
        for neighbor, weight in graph[curr_node]:
            if neighbor in visited:
                continue
                
            new_cost = curr_cost + weight
            
            # Jika menemukan jalur yang lebih murah
            if neighbor not in cost_dict or new_cost < cost_dict[neighbor]:
                cost_dict[neighbor] = new_cost
                parent[neighbor] = curr_node
                heapq.heappush(min_heap, (new_cost, neighbor))
                
    # Menghentikan perekaman metrik
    end_time = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    exec_time = end_time - start_time
    peak_mem_mb = peak_mem / (1024 * 1024) # Konversi ke Megabyte (MB)
    
    # Rekonstruksi rute (Backtracking)
    path = []
    if target in parent or source == target:
        node = target
        while node != source:
            path.append(node)
            node = parent[node]
        path.append(source)
        path.reverse()
        
    return path, exec_time, peak_mem_mb

def bellman_ford_segmentation(graph, source, target):
    """
    Mencari rute terpendek menggunakan algoritma Bellman-Ford.
    Mampu memproses bobot negatif, namun membutuhkan waktu iterasi O(V * E).
    """
    print(f"\n[Bellman-Ford] Memulai pencarian rute dari {source} ke {target}...")
    print("Peringatan: Proses ini mungkin memakan waktu lebih lama dari Dijkstra.")
    
    tracemalloc.start()
    start_time = time.perf_counter()
    
    # 1. Inisialisasi
    distances = {node: float('inf') for node in graph}
    distances[source] = 0
    parent = {}
    
    vertices = list(graph.keys())
    num_vertices = len(vertices)
    
    # 2. Relaksasi Edge sebanyak (V - 1) kali
    for i in range(num_vertices - 1):
        updated = False
        for u in vertices:
            if distances[u] != float('inf'):
                for v, weight in graph[u]:
                    if distances[u] + weight < distances[v]:
                        distances[v] = distances[u] + weight
                        parent[v] = u
                        updated = True
        
        # Optimasi: Early Stopping jika tidak ada pembaruan jarak lagi
        if not updated:
            print(f"   -> Early stopping aktif pada iterasi ke-{i+1}!")
            break
            
    # 3. Deteksi Siklus Negatif (Opsional, tapi penting untuk karakteristik Bellman-Ford)
    # Jika masih ada yang bisa diperbarui setelah V-1 iterasi, berarti ada siklus negatif
    negative_cycle = False
    for u in vertices:
        if distances[u] != float('inf'):
            for v, weight in graph[u]:
                if distances[u] + weight < distances[v]:
                    negative_cycle = True
                    break
        if negative_cycle:
            break
            
    if negative_cycle:
        print("   -> PERINGATAN: Terdeteksi Siklus Bobot Negatif (Negative Weight Cycle) pada graf citra!")
            
    end_time = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    exec_time = end_time - start_time
    peak_mem_mb = peak_mem / (1024 * 1024)
    
    # 4. Rekonstruksi Rute
    path = []
    if target in parent or source == target:
        node = target
        while node != source:
            path.append(node)
            node = parent.get(node)
            # Mencegah infinite loop jika terjadi siklus negatif saat merekonstruksi
            if node is None or node in path: 
                break
        path.append(source)
        path.reverse()
        
    return path, exec_time, peak_mem_mb

# --- BLOK EKSEKUSI ---
if __name__ == "__main__":
    try:
        img_original = get_standard_image()
        
        # DOWN-SCALING UNTUK PENGUJIAN BELLMAN-FORD
        # Mengecilkan gambar menjadi 64x64 piksel agar Bellman-Ford bisa selesai dalam hitungan detik/menit
        img_small = cv2.resize(img_original, (64, 64))
        
        img_noisy = add_gaussian_noise(img_small, std=30)
        
        print(f"Dimensi citra setelah diperkecil: {img_noisy.shape} piksel.")
        
        print("\nMemulai proses pemodelan graf...")
        image_graph = build_image_graph(img_noisy, penalty_theta=200)
        print(f"Pemodelan graf selesai! Total Simpul: {len(image_graph)}")
        
        # Koordinat disesuaikan dengan ukuran gambar yang baru (64x64)
        titik_awal = (5, 5)
        titik_akhir = (55, 55)
        
        # ==========================================
        # EKSEKUSI DIJKSTRA
        # ==========================================
        rute_dijkstra, waktu_djk, memori_djk = dijkstra_segmentation(
            graph=image_graph, source=titik_awal, target=titik_akhir
        )
        print(f"Hasil Dijkstra -> Waktu: {waktu_djk:.4f} detik | Memori: {memori_djk:.4f} MB | Panjang Rute: {len(rute_dijkstra)}")
        
        # ==========================================
        # EKSEKUSI BELLMAN-FORD
        # ==========================================
        rute_bf, waktu_bf, memori_bf = bellman_ford_segmentation(
            graph=image_graph, source=titik_awal, target=titik_akhir
        )
        print(f"Hasil Bellman-Ford -> Waktu: {waktu_bf:.4f} detik | Memori: {memori_bf:.4f} MB | Panjang Rute: {len(rute_bf)}")
        
    except Exception as e:
        print(f"Error: {e}")