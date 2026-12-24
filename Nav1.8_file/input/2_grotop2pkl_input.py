# x,y,x,charge,atom

import numpy as np
import pickle


def parse_gro_file(gro_file):
    """解析GROMACS的GRO文件，提取原子坐标信息"""
    with open(gro_file, 'r') as f:
        lines = f.readlines()

    # 跳过标题行和原子数行
    num_atoms = int(lines[1].strip())
    atoms = []
    for line in lines[2:2 + num_atoms]:  # 只读取原子行
        # GRO文件格式：residue_number residue_name atom_name atom_number x y z
        residue_num = int(line[:5].strip())
        residue_name = line[5:10].strip()
        atom_name = line[10:15].strip()
        atom_num = int(line[15:20].strip())
        x = float(line[20:28].strip())
        y = float(line[28:36].strip())
        z = float(line[36:44].strip())

        atoms.append({
            'residue_num': residue_num,
            'residue_name': residue_name,
            'atom_name': atom_name,
            'atom_num': atom_num,
            'x': x,
            'y': y,
            'z': z
        })

    return atoms


def parse_top_file(top_file):
    """解析GROMACS的TOP文件，提取原子电荷信息"""
    with open(top_file, 'r') as f:
        lines = f.readlines()

    # 找到 [ atoms ] 部分
    atoms_section = False
    charges = {}
    for line in lines:
        line = line.strip()
        if line.startswith('[ atoms ]'):
            atoms_section = True
            continue
        if atoms_section and line.startswith('['):
            break  # 其他部分开始，退出
        if atoms_section and line and not line.startswith(';'):
            # TOP文件格式：nr type resnr residue atom cgnr charge mass
            parts = line.split()
            if len(parts) >= 7:  # 确保有电荷信息
                atom_num = int(parts[0])
                charge = float(parts[6])
                charges[atom_num] = charge

    return charges


def combine_data(atoms, charges):
    """合并GRO和TOP文件的数据"""
    combined = []
    for atom in atoms:
        atom_num = atom['atom_num']
        if atom_num in charges:
            combined.append({
                'atom_num': atom_num,
                'atom_name': atom['atom_name'],
                'residue_name': atom['residue_name'],
                'residue_num': atom['residue_num'],
                'x': atom['x'],
                'y': atom['y'],
                'z': atom['z'],
                'charge': charges[atom_num]
            })
        else:
            print(f"Warning: Atom number {atom_num} not found in TOP file.")
    return combined


def save_to_file(data, output_file):
    """将数据保存到文件"""
    with open(output_file+".txt", 'w') as f:
        f.write("atom_num,atom_name,residue_name,residue_num,x,y,z,charge\n")
        for entry in data:
            f.write(f"{entry['atom_num']},{entry['atom_name']},{entry['residue_name']},{entry['residue_num']},"
                    f"{entry['x']:.3f},{entry['y']:.3f},{entry['z']:.3f},{entry['charge']:.4f}\n")

def save_to_pkl(data, output_file):
    """将数据保存到文件"""
    #reform the data
    pkdata=[]
    for entry in data:
        #print(entry)
        if entry['atom_name'][0]=='H':
            continue
        else:
            pkdata.append([np.float64(entry['x']),np.float64(entry['y']),np.float64(entry['z']),np.float64(entry['charge']),np.float64(vcb[entry['atom_name'][0]])])
    with open(output_file+".pkl",'wb') as f:
        pickle.dump(pkdata, f)



def main():
    gro_file = input("Enter the path to the GRO file: ")
    top_file = input("Enter the path to the TOP file: ")
    output_file = input("Enter the path for the output file: ")

    atoms = parse_gro_file(gro_file)
    charges = parse_top_file(top_file)
    combined_data = combine_data(atoms, charges)
    save_to_file(combined_data, output_file)
    save_to_pkl(combined_data, output_file)

    print(f"Data successfully saved to {output_file}")


if __name__ == "__main__":
    vcb = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'S': 4}
    main()