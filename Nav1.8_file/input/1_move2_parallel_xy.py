# transform_keep_relative.py
import numpy as np
import sys,os



def parse_atom_lines(atom_lines):
    coords = []
    atom_indices = []  # 保存原始行索引或顺序
    atom_lines_parsed = []
    for i, L in enumerate(atom_lines):
        if L.startswith(("ATOM  ", "HETATM")):
            try:
                x = float(L[30:38]); y = float(L[38:46]); z = float(L[46:54])
            except:
                # 如果解析失败，跳过该行
                continue
            coords.append([x,y,z])
            atom_lines_parsed.append(L)
    if len(coords) == 0:
        return np.empty((0,3)), []
    return np.array(coords, dtype=float), atom_lines_parsed

# 3) PCA 获取法向量（拟合平面的法向量为最小特征向量）
def pca_normal(vecs):
    # vecs: Nx3
    if vecs.shape[0] < 3:
        # 少于 3 个点无法稳定地计算法向量，返回 z 方向
        return np.array([0.0, 0.0, 1.0])
    cov = np.cov(vecs.T)
    eigvals, eigvecs = np.linalg.eigh(cov)  # 升序特征值
    normal = eigvecs[:, 0]  # 对应最小特征值
    # 归一化
    nrm = np.linalg.norm(normal)
    if nrm == 0:
        return np.array([0.0, 0.0, 1.0])
    return normal / nrm

# 6) 把变换后的坐标写回 PDB 行（替换 30:54 字段）
def replace_coords_in_lines(all_lines, atom_lines_original, new_coords):
    out_lines = []
    idx = 0
    for L in all_lines:
        if L.startswith(("ATOM  ", "HETATM")):
            if idx < new_coords.shape[0]:
                x,y,z = new_coords[idx]
                # 保持其它字段不变，替换坐标字段 (cols 31-54: python slice 30:54)
                newline = L[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + L[54:]
                out_lines.append(newline)
                idx += 1
            else:
                # 原子行数与 coords 不一致时，保留原行
                out_lines.append(L)
        else:
            out_lines.append(L)
    return out_lines

def move2paraxy(input_pdb,output_pdb):
    # 读取 PDB 文件为行列表，并按第一个 TER 分割成两个部分（含 TER 属于第一部分）
    with open(input_pdb, 'r') as f:
        lines = f.readlines()

    mol1_lines = []
    mol2_lines = []
    mode = 1
    ter_seen = False
    for L in lines:
        if L.startswith("TER"):
            # 把 TER 行放入第一部分，并切换到第二部分
            mol1_lines.append(L)
            mode = 2
            ter_seen = True
            continue
        if mode == 1:
            mol1_lines.append(L)
        else:
            mol2_lines.append(L)

    if not ter_seen:
        print("警告: 未检测到 TER。脚本假定 PDB 以 TER 分割两个分子。")



    coords1, atom_lines1 = parse_atom_lines(mol1_lines)
    coords2, atom_lines2 = parse_atom_lines(mol2_lines)

    if coords1.size == 0:
        raise SystemExit("错误：第一个分子未找到任何 ATOM/HETATM 行。请确认 PDB 以 TER 分割并包含原子记录。")

    if coords2.size == 0:
        print("警告：未在第二部分检测到 ATOM/HETATM 行。脚本仍会对第一部分进行对齐。")

    # 1) 计算第一个分子的质心（算术平均）
    centroid1 = coords1.mean(axis=0)

    # 2) 平移：将两个分子都减去 centroid1（保持相对位置）
    coords1_t = coords1 - centroid1
    coords2_t = coords2 - centroid1 if coords2.size != 0 else coords2



    n = pca_normal(coords1_t)

    # 4) 计算旋转矩阵，将 n 旋转到 z = (0,0,1)
    z = np.array([0.0, 0.0, 1.0])
    dot = np.dot(n, z)
    dot = np.clip(dot, -1.0, 1.0)

    if np.allclose(np.abs(dot), 1.0, atol=1e-12):
        # 共线或反向
        if dot > 0:
            R = np.eye(3)
        else:
            # 180度旋转：选取任意与 z 垂直的轴（例如 x 轴）
            # 这里用绕 x 轴 180° 的旋转（可替代）
            R = np.array([[1.0, 0.0, 0.0],
                          [0.0, -1.0, 0.0],
                          [0.0, 0.0, -1.0]])
    else:
        axis = np.cross(n, z)
        axis_norm = np.linalg.norm(axis)
        axis = axis / axis_norm
        angle = np.arccos(dot)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K.dot(K))

    # 5) 对两个分子应用旋转（保持相对位置）
    coords1_r = (R.dot(coords1_t.T)).T
    coords2_r = (R.dot(coords2_t.T)).T if coords2.size != 0 else coords2

    # 重要：**不做任何额外的沿 Z 平移** —— 保持第二个分子的原有相对位置



    mol1_out_lines = replace_coords_in_lines(mol1_lines, atom_lines1, coords1_r)
    mol2_out_lines = replace_coords_in_lines(mol2_lines, atom_lines2, coords2_r) if coords2.size != 0 else mol2_lines

    # 合并并写出
    with open(output_pdb, 'w') as fo:
        for L in mol1_out_lines:
            fo.write(L)
        # 确保第一部分有 TER（如果原文件没有，我们保留现状）
        if not any(x.startswith("TER") for x in mol1_out_lines):
            fo.write("TER\n")
        for L in mol2_out_lines:
            fo.write(L)
        fo.write("END\n")

    print("处理完成：")
    print(" - 第一个分子质心已移到原点并对齐主平面到 XY。")
    print(" - 对第二个分子应用了相同的平移与旋转，但未做额外上移（保持相对位置）。")
    print("输出文件：", output_pdb)


if __name__ == '__main__':
    # set the file list for combine
    floder_name = 'interface-test'
    docList = os.listdir(floder_name)
    pdbdoc_l = []
    for xdl in docList:
        if xdl[-3:] == 'pdb':
            pdbdoc_l.append(xdl)
    print(len(pdbdoc_l))
    for pdid in pdbdoc_l:
        move2paraxy(floder_name+'\\'+pdid, floder_name+'_zc\\'+pdid)

    #input_pdb = "rf-1a0h_A_B_f_c.pdb"       # 改成你的文件名
    #output_pdb = "output_transformed_1a0h_A_B_f_c.pdb"
    #move2paraxy(input_pdb, output_pdb)