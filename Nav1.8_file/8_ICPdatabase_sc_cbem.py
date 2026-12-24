from pycpd import RigidRegistration
import numpy as np
import pandas as pd
import pickle,time


def normzero(data):
    x_mean_target = data[:, 0].mean()
    y_mean_target = data[:, 1].mean()
    z_mean_target = data[:, 2].mean()

    return data - [x_mean_target, y_mean_target, z_mean_target]


def eculidDisSim(x, y):
    '''
    欧几里得相似度
    '''
    return np.sqrt(sum(pow(a - b, 2) for a, b in zip(x, y)))


def list2array(x):
    dff = pd.concat([pd.DataFrame({'{}'.format(index): labels}) for index, labels in enumerate(x)], axis=1)
    return dff.fillna(0).values.T.astype(float)


def compE(x, y):
    if x > 0 and y < 0:
        return -1
    elif x < 0 and y > 0:
        return -1
    else:
        return abs(abs(x) - abs(y))


def compM(x, y):
    if x == y:
        return 1
    else:
        return -1


if __name__ == '__main__':
    a_fix = np.load('idlsuf/idesuf_dis350_cbem_hnav184_3.npy')
    longs=313 # the length of idelsurf
    target = normzero(a_fix[0:longs, 0:3])  # Modify the length according to the actual situation
    # load database
    # source = normzero(np.loadtxt('pc_mov.txt'))  # change to file and use [:,0:3] to extract xyz
    vcb = {0: 0, 1: 11, 2: 14, 3: 16, 4: 18}
    image_target_list = []
    with open('database\\cyc5pep_Dataset\\map.txt', 'r') as fp:
        content = fp.readlines()
    str_list = [s.rstrip().split() for s in content]
    image_target_list = [x for x in str_list]
    # score list
    dis_all=[]
    e_all=[]
    m_all=[]
    for i in image_target_list:
        bg=time.time()
        with open(i[0], 'rb') as f:
            datainfo = pickle.load(f)
        source = np.array(datainfo)
        # create a RigidRegistration object
        reg = RigidRegistration(X=target, Y=normzero(source[:, 0:3]))
        # run the registration & collect the results
        TY, (s_reg, R_reg, t_reg) = reg.register()
        #print('Target\n', target)
        #print('Source\n', source)
        #print('TY\n', TY)  # TY is the transformed source points
        #print('s_reg\n', s_reg)  # s_reg the scale of the registration
        #print('R_reg\n', R_reg)  # R_reg the rotation matrix of the registration
        #print('t_reg\n', t_reg)  # t_reg the translation of the registration
        # get the list to coresponding point for charge
        colist = []
        #dislist = []
        TY2=TY
        xi = 0
        # 点对点比较
        if len(target) <= len(source):
            for x in target:
                dilist = []
                dilist_r=[]
                for y in TY2:
                    dilist.append(eculidDisSim(x, y))
                for y in TY:
                    dilist_r.append(eculidDisSim(x, y))
                colist.append([xi, dilist_r.index(min(dilist)), min(dilist)])
                #dislist.append(dilist)
                xi += 1
                TY2=np.delete(TY2, dilist.index(min(dilist)),0)
        else:# len(target) > len(source)
            target2=target
            for y in source:
                dilist = []
                dilist_r = []
                for x in target2:
                    dilist.append(eculidDisSim(x, y))
                for x in target:
                    dilist_r.append(eculidDisSim(x, y))
                colist.append([dilist_r.index(min(dilist)), xi, min(dilist)])
                xi += 1
                target2=np.delete(target2, dilist.index(min(dilist)),0)

        # rerange the link between target and source
        #dismtx = list2array(dislist)
        '''
        targeet 9
        source 7
        [x1,x2,x3,x4,x5,x6,x7,x8,x9]
        [y1,y2,y3,y4,y5,y6,y7]
        
        dilis:
        [x1y1,x1y2,x1y3,x1y4,x1y5,x1y6,x1y7]
        [x2y1,x2y2,x2y3,x2y4,x2y5,x2y6,x2y7]
        [x3y1,x3y2,x3y3,x3y4,x3y5,x3y6,x3y7]
        [x4y1,x4y2,x4y3,x4y4,x4y5,x4y6,x4y7]
        [x5y1,x5y2,x5y3,x5y4,x5y5,x5y6,x5y7]
        [x6y1,x6y2,x6y3,x6y4,x6y5,x6y6,x6y7]
        [x7y1,x7y2,x7y3,x7y4,x7y5,x7y6,x7y7]
        [x8y1,x8y2,x8y3,x8y4,x8y5,x8y6,x8y7]
        [x9y1,x9y2,x9y3,x9y4,x9y5,x9y6,x9y7]
         
        '''
        # all distence/ number
        discp = np.array(colist)[:,-1].sum()/len(colist) # distence
        elis = []  # charge
        mlis = []  # Mass
        for ix in colist:
            #discp.append(eculidDisSim(target[ix[0]], TY[ix[1]]))
            elis.append(compE(a_fix[0:longs][ix[0]][3], source[ix[1]][3]))
            mlis.append(compM(a_fix[0:longs][ix[0]][4], vcb[source[ix[1]][4]]))
        # do score
        dis_all.append(discp)
        e_all.append(elis)
        m_all.append(mlis)
        #print(time.time()-bg,i)
    # screen the top candidate
    print(len(dis_all))
    with open('dis_bchhh_cbem350_hnav184_3.pkl',"wb") as fs:
        pickle.dump(dis_all, fs)
    print(len(e_all))
    with open('e_bchhh_cbem350_hnav184_3.pkl',"wb") as fs:
        pickle.dump(e_all, fs)
    print(len(m_all))
    with open('m_bchhh_cbem350_hnav184_3.pkl',"wb") as fs:
        pickle.dump(m_all, fs)

